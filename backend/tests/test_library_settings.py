"""Settings -> Library: share location, folders to index, PC paths and the web address."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from typer.testing import CliRunner

from app import overrides
from app.cli import app as cli
from app.enums import JobStatus, PathFlag
from app.models import ImagePath, Job
from app.pipeline import location
from app.pipeline import scan as scan_mod
from app.settings import settings


@pytest.fixture
def smb(monkeypatch):
    """The library as it is mounted on a typical Docker Desktop setup: an SMB share."""
    for key, value in {
        "library_source": "smb",
        "nas_host": "192.168.1.20",
        "smb_share": "media/art/anime",
        "smb_version": "3.0",
        "smb_username": "artuser",
        "library_mode": "rw",
    }.items():
        monkeypatch.setattr(settings, key, value)


@pytest.fixture
def three_folders(session, library, make_image):
    paths = {
        "a": make_image("a/one.png", seed=1),
        "ab": make_image("ab/two.png", seed=2),
        "c": make_image("c/deep/three.png", seed=3),
    }
    scan_mod.scan(session, root=library)
    session.commit()
    ids = {p.path: p.image_id for p in session.execute(select(ImagePath)).scalars()}
    return {key: ids[path.as_posix()] for key, path in paths.items()}


def _visible(client) -> set[int]:
    return {i["id"] for i in client.get("/api/search?q=").json()["items"]}


# ------------------------------------------------------------------- folders to index


def test_folder_setting_is_validated_and_normalised():
    assert overrides.coerce("scan_folders", " a \n\n c/deep \n") == "a\nc/deep"
    assert overrides.coerce("scan_folders", "Hears nothing, 1") == "Hears nothing, 1"  # commas ok
    for bad in ("../etc", "/library/a", "C:\\art", "a/../../b"):
        with pytest.raises(ValueError):
            overrides.coerce("scan_folders", bad)


def test_only_chosen_folders_are_indexed_and_shown(
    client, session, library, three_folders, make_image
):
    ids = three_folders
    r = client.put("/api/settings", json={"values": {"scan_folders": "a\nc/deep"}})
    assert r.status_code == 200, r.text
    assert set(r.json()["jobs"]) == {"scan", "dedup"}
    assert _visible(client) == {ids["a"], ids["c"]}  # "ab" is hidden, not deleted

    # a new file outside the chosen folders is not indexed; one inside is
    make_image("ab/new.png", seed=7)
    make_image("a/new.png", seed=8)
    stats = scan_mod.scan(session)
    session.commit()
    assert stats.new_images == 1
    known = set(session.execute(select(ImagePath.path)).scalars())
    assert (library / "a" / "new.png").as_posix() in known
    assert (library / "ab" / "new.png").as_posix() not in known
    # scanning "a" must not flag files in "ab" missing ("/library/a" is a prefix of "/library/ab")
    flags = dict(session.execute(select(ImagePath.image_id, ImagePath.flag)).all())
    assert flags[ids["ab"]] == PathFlag.ok

    # back to the whole library: everything is visible again
    assert client.delete("/api/settings/scan_folders").status_code == 200
    assert ids["ab"] in _visible(client)


def test_a_missing_chosen_folder_does_not_flag_anything(
    session, library, three_folders, monkeypatch
):
    monkeypatch.setattr(settings, "scan_folders", "a\nrenamed-away")
    stats = scan_mod.scan(session)
    session.commit()
    assert any("renamed-away" in e for e in stats.errors)
    assert stats.missing == 0


def test_folder_picker_lists_sub_folders(client, library, three_folders, monkeypatch):
    (library / "@eaDir").mkdir()
    (library / settings.trash_dir).mkdir()
    monkeypatch.setattr(settings, "scan_folders", "c/deep")
    top = client.get("/api/library/folders").json()
    assert [f["name"] for f in top["folders"]] == ["a", "ab", "c"]  # NAS junk and trash hidden
    deep = client.get("/api/library/folders?under=c").json()
    assert deep["folders"] == [{"name": "deep", "path": "c/deep", "included": True}]
    assert client.get("/api/library/folders?under=../..").status_code == 422
    assert client.get("/api/library/folders?under=nope").status_code == 404


# ------------------------------------------------------------------- PC location


def test_pc_path_defaults_to_the_smb_share(client, smb, three_folders):
    detail = client.get(f"/api/images/{three_folders['c']}").json()
    assert detail["paths"][0]["client_path"] == r"\\192.168.1.20\media\art\anime\c\deep\three.png"


def test_pc_path_follows_the_setting(client, smb, three_folders):
    client.put("/api/settings", json={"values": {"library_client_path": "X:\\Art\\anime\\"}})
    detail = client.get(f"/api/images/{three_folders['a']}").json()
    assert detail["paths"][0]["client_path"] == r"X:\Art\anime\a\one.png"
    client.put("/api/settings", json={"values": {"library_client_path": "/Volumes/anime"}})
    detail = client.get(f"/api/images/{three_folders['a']}").json()
    assert detail["paths"][0]["client_path"] == "/Volumes/anime/a/one.png"


def test_no_pc_path_without_a_share_or_setting(client, three_folders):
    detail = client.get(f"/api/images/{three_folders['a']}").json()
    assert detail["paths"][0]["client_path"] is None


# ------------------------------------------------------------------- share location


def test_location_change_is_stored_as_pending_and_printed_for_the_script(client, smb):
    page = client.get("/api/library/location").json()
    assert page["current"]["url"] == "smb://192.168.1.20/media/art/anime"
    assert page["pending"] is None and "password" not in str(page).lower().replace(
        "ask-password", ""
    )

    r = client.put(
        "/api/library/location",
        json={"nas_host": "nas.local", "smb_share": "\\art\\manga\\", "library_mode": "ro"},
    )
    assert r.status_code == 200, r.text
    page = r.json()
    assert page["pending"]["smb_share"] == "art/manga"
    assert page["changes"] == {
        "library_mode": ["rw", "ro"],
        "nas_host": ["192.168.1.20", "nas.local"],
        "smb_share": ["media/art/anime", "art/manga"],
    }

    out = CliRunner().invoke(cli, ["library-target"])
    assert out.exit_code == 0, out.output
    lines = out.output.splitlines()
    assert lines[0] == "LIBRARY_SOURCE=smb"
    assert {"NAS_HOST=nas.local", "SMB_SHARE=art/manga", "LIBRARY_MODE=ro"} <= set(lines)
    assert {"SMB_FILE_MODE=0444", "SMB_DIR_MODE=0555"} <= set(lines)
    assert not any(line.startswith("SMB_PASSWORD") for line in lines)

    assert CliRunner().invoke(cli, ["library-target", "--clear"]).exit_code == 0
    assert CliRunner().invoke(cli, ["library-target"]).output == ""
    assert client.get("/api/library/location").json()["pending"] is None


@pytest.mark.parametrize(
    "body, message",
    [
        ({"nas_host": "nas;rm -rf", "smb_share": "art"}, "host name"),
        ({"nas_host": "nas", "smb_share": "art/../etc"}, "share name"),
        ({"nas_host": "nas", "smb_share": "art$`whoami`"}, "not allowed"),
        ({"nas_host": "nas", "smb_share": "art", "smb_username": "a,uid=0"}, "cannot contain"),
        ({"nas_host": "nas", "smb_share": "art", "smb_version": "9"}, "SMB version"),
        ({"source": "nfs", "nas_host": "nas", "nfs_export": "/x"}, "compose overlay"),
        ({"nas_host": "192.168.1.20", "smb_share": "media/art/anime"}, "already"),
    ],
)
def test_bad_locations_are_refused(client, smb, body, message):
    r = client.put("/api/library/location", json=body)
    assert r.status_code == 422 and message in r.json()["detail"], r.text


def test_bind_and_nfs_libraries(monkeypatch):
    monkeypatch.setattr(settings, "library_source", "nfs")
    monkeypatch.setattr(settings, "nas_host", "truenas")
    monkeypatch.setattr(settings, "nfs_export", "/mnt/tank/art")
    assert settings.library_url == "nfs://truenas/mnt/tank/art"
    target = location.validate_target({"nas_host": "truenas", "nfs_export": "mnt/tank/manga"})
    assert location.env_lines(target)[:3] == [
        "LIBRARY_SOURCE=nfs",
        "NAS_HOST=truenas",
        "NFS_EXPORT=/mnt/tank/manga",
    ]
    monkeypatch.setattr(settings, "library_source", "bind")
    target = location.validate_target({"library_host_path": "/mnt/art"})
    assert "LIBRARY_HOST_PATH=/mnt/art" in location.env_lines(target)


# ------------------------------------------------------------------- web address


def test_board_works_under_a_base_path(monkeypatch):
    """Behind a proxy that keeps /artwork in the URL, and one that strips it."""
    from app.api.deps import hash_password
    from app.main import create_app

    monkeypatch.setattr(settings, "base_path", "/artwork")
    monkeypatch.setattr(settings, "auth_mode", "password")
    monkeypatch.setattr(settings, "password_hash", hash_password("correct horse"))
    with TestClient(create_app()) as c:
        for prefix in ("/artwork", ""):
            assert c.get(f"{prefix}/api/config").status_code == 200
            assert c.get(f"{prefix}/api/search").status_code == 401  # still behind the login
            assert c.get(f"{prefix}/thumbs/1/256").status_code == 401
        assert c.post("/artwork/api/login", json={"password": "correct horse"}).status_code == 200
        assert c.get("/artwork/api/search").status_code == 200


def test_saving_folders_pulls_the_scheduled_scan_forward(client, session):
    import datetime as dt

    from app.enums import JobType
    from app.pipeline import queue

    later = dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)
    job = queue.enqueue(session, JobType.scan, {}, dedupe_key="scan", run_after=later)
    session.commit()
    r = client.put("/api/settings", json={"values": {"scan_folders": "a"}})
    assert r.json()["jobs"]["scan"] == job.id
    session.expire_all()
    pending = session.execute(select(Job).where(Job.id == job.id)).scalar_one()
    assert pending.status == JobStatus.pending
    assert pending.run_after.replace(tzinfo=dt.UTC) <= dt.datetime.now(dt.UTC)

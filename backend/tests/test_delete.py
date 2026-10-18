"""Deleting selected artwork: the files leave the library (NAS) folder, to its trash or for good."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app.enums import DetectionStatus, PathFlag
from app.models import Cluster, Detection, Image, ImagePath
from app.pipeline import scan as scan_mod
from app.settings import settings


@pytest.fixture
def deletable(monkeypatch):
    monkeypatch.setattr(settings, "allow_delete", True)


@pytest.fixture
def artworks(session, library, make_image):
    """Three artworks; ``a/one.png`` has a downloader ``.json`` sidecar next to it."""
    paths = [make_image("a/one.png", seed=1), make_image("a/two.png", seed=2)]
    paths.append(make_image("b/three.png", seed=3))
    paths[0].with_name("one.png.json").write_text('{"id": 1}')
    scan_mod.scan(session, root=library)
    session.commit()
    ids = {p.path: p.image_id for p in session.execute(select(ImagePath)).scalars()}
    return paths, [ids[p.as_posix()] for p in paths]


def test_delete_is_refused_while_disabled(client, artworks):
    paths, ids = artworks
    r = client.post("/api/images/delete", json={"image_ids": ids[:1]})
    assert r.status_code == 409 and "ALLOW_DELETE" in r.json()["detail"]
    assert paths[0].is_file()
    assert client.get("/api/delete/status").json()["enabled"] is False


def test_move_selected_to_trash_and_restore(client, session, library, artworks, deletable):
    paths, ids = artworks
    assert client.get("/api/delete/status").json()["enabled"] is True
    r = client.post("/api/images/delete", json={"image_ids": ids[:2]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["trashed_files"] == 2 and body["trashed_images"] == 2 and body["errors"] == []

    # gone from its folder on the share, together with the metadata sidecar
    assert not paths[0].exists() and not paths[1].exists()
    assert not paths[0].with_name("one.png.json").exists()
    trash = library / settings.trash_dir / "a"
    assert (trash / "one.png").is_file() and (trash / "one.png.json").is_file()
    assert paths[2].is_file()  # not selected: untouched

    # hidden from the library, listed in the trash
    found = {i["id"] for i in client.get("/api/search?q=").json()["items"]}
    assert found == {ids[2]}
    assert {i["image_id"] for i in client.get("/api/trash").json()["items"]} == set(ids[:2])

    assert client.post(f"/api/trash/{ids[0]}/restore").status_code == 200
    assert paths[0].is_file() and paths[0].with_name("one.png.json").is_file()


def test_permanent_delete_erases_from_disk_and_database(
    client, session, library, artworks, deletable
):
    paths, ids = artworks
    r = client.post("/api/images/delete", json={"image_ids": ids[:1], "permanent": True})
    assert r.status_code == 422  # must be confirmed: cannot be undone
    assert paths[0].is_file()

    r = client.post(
        "/api/images/delete", json={"image_ids": ids[:1], "permanent": True, "confirm": True}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted_files"] == 1 and body["removed_images"] == 1 and body["errors"] == []
    assert not paths[0].exists() and not paths[0].with_name("one.png.json").exists()
    assert not (library / settings.trash_dir / "a" / "one.png").exists()
    assert session.get(Image, ids[0]) is None
    assert client.get(f"/api/images/{ids[0]}").status_code == 404
    assert paths[1].is_file() and paths[2].is_file()

    # a rescan does not bring it back
    scan_mod.scan(session, root=library)
    session.commit()
    assert (
        session.execute(select(ImagePath).where(ImagePath.path == paths[0].as_posix())).first()
        is None
    )


def test_permanent_delete_of_an_already_trashed_image(
    client, session, library, artworks, deletable
):
    paths, ids = artworks
    client.post("/api/images/delete", json={"image_ids": [ids[1]]})
    assert (library / settings.trash_dir / "a" / "two.png").is_file()
    r = client.post(
        "/api/images/delete", json={"image_ids": [ids[1]], "permanent": True, "confirm": True}
    )
    assert r.json()["deleted_files"] == 1 and r.json()["removed_images"] == 1
    assert not (library / settings.trash_dir / "a").exists()  # empty trash folders pruned


def test_permanent_delete_removes_an_image_whose_file_is_already_gone(
    client, session, library, artworks, deletable
):
    paths, ids = artworks
    paths[2].unlink()  # deleted on the NAS behind the app's back
    scan_mod.scan(session, root=library, force_missing=True)
    session.commit()
    assert session.execute(select(ImagePath.flag).where(ImagePath.image_id == ids[2])).scalar() == (
        PathFlag.missing
    )
    r = client.post(
        "/api/images/delete", json={"image_ids": [ids[2]], "permanent": True, "confirm": True}
    )
    assert r.json()["removed_images"] == 1
    assert session.get(Image, ids[2]) is None


def test_every_copy_of_the_selected_artwork_is_deleted(
    client, session, library, artworks, deletable
):
    paths, ids = artworks
    copy = library / "c" / "one_again.png"
    copy.parent.mkdir()
    copy.write_bytes(paths[0].read_bytes())  # identical file in another folder
    scan_mod.scan(session, root=library)
    session.commit()
    assert len(session.execute(select(ImagePath).where(ImagePath.image_id == ids[0])).all()) == 2

    r = client.post("/api/images/delete", json={"image_ids": [ids[0]]})
    assert r.json()["trashed_files"] == 2
    assert not paths[0].exists() and not copy.exists()


def test_permanent_delete_refreshes_character_clusters(client, session, artworks, deletable):
    _paths, ids = artworks
    cluster = Cluster(size=2)
    session.add(cluster)
    session.flush()
    for image_id, value in ((ids[0], 1.0), (ids[1], 0.0)):
        vec = [0.0] * 768
        vec[0], vec[1] = value, 1.0 - value
        session.add(
            Detection(
                image_id=image_id,
                x=0,
                y=0,
                w=1,
                h=1,
                embedding=vec,
                cluster_id=cluster.id,
                status=DetectionStatus.unassigned,
            )
        )
    session.commit()

    r = client.post(
        "/api/images/delete", json={"image_ids": [ids[0]], "permanent": True, "confirm": True}
    )
    assert r.status_code == 200, r.text
    session.expire_all()
    cluster = session.get(Cluster, cluster.id)
    assert cluster.size == 1
    assert cluster.centroid is not None and cluster.centroid[1] == pytest.approx(1.0, abs=1e-3)


def test_a_shared_name_json_stays_with_the_other_image(
    client, session, library, make_image, deletable
):
    """``art.json`` next to ``art.png`` and ``art.jpg`` describes both: it is not moved."""
    png = make_image("s/art.png", seed=4)
    jpg = make_image("s/art.jpg", seed=5)
    solo = make_image("s/solo.png", seed=6)
    (library / "s" / "art.json").write_text("{}")
    (library / "s" / "solo.json").write_text("{}")
    scan_mod.scan(session, root=library)
    session.commit()
    ids = {p.path: p.image_id for p in session.execute(select(ImagePath)).scalars()}

    r = client.post(
        "/api/images/delete", json={"image_ids": [ids[png.as_posix()], ids[solo.as_posix()]]}
    )
    assert r.json()["trashed_files"] == 2
    assert jpg.is_file() and (library / "s" / "art.json").is_file()  # still art.jpg's
    assert not (library / "s" / "solo.json").exists()
    assert (library / settings.trash_dir / "s" / "solo.json").is_file()

    r = client.post(
        "/api/images/delete",
        json={"image_ids": [ids[solo.as_posix()]], "permanent": True, "confirm": True},
    )
    assert r.json()["deleted_files"] == 1
    assert not (library / settings.trash_dir / "s" / "solo.json").exists()


def test_queued_work_follows_the_artwork(client, session, artworks, deletable):
    """Trashed or erased images drop their queued tagging; a restore queues it again."""
    from app.enums import JobStatus
    from app.models import Job

    _paths, ids = artworks

    def queued(image_id):
        return set(
            session.execute(
                select(Job.dedupe_key).where(
                    Job.dedupe_key.in_([f"tag:{image_id}", f"detect:{image_id}"]),
                    Job.status == JobStatus.pending,
                )
            ).scalars()
        )

    assert queued(ids[0]) == {f"tag:{ids[0]}", f"detect:{ids[0]}"}  # from the scan
    client.post("/api/images/delete", json={"image_ids": [ids[0]]})
    session.expire_all()
    assert queued(ids[0]) == set()
    client.post(f"/api/trash/{ids[0]}/restore")
    session.expire_all()
    assert queued(ids[0]) == {f"tag:{ids[0]}", f"detect:{ids[0]}"}

    client.post(
        "/api/images/delete", json={"image_ids": [ids[1]], "permanent": True, "confirm": True}
    )
    session.expire_all()
    assert queued(ids[1]) == set()

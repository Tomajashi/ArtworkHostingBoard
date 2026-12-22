"""Where the pictures are: setup, the mount keeper's logic, and staying safe while offline."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from app import library_config as lc
from app import mountd
from app.enums import JobStatus, JobType, PathFlag
from app.models import ImagePath, Job
from app.pipeline import location, queue
from app.pipeline import scan as scan_mod
from app.settings import settings


@pytest.fixture(autouse=True)
def clean_files():
    """No saved location, password, keeper socket or status between tests."""
    paths = [lc.config_file(), lc.secret_file(), lc.socket_path(), lc.status_file()]
    for path in paths:
        path.unlink(missing_ok=True)
    yield
    for path in paths:
        path.unlink(missing_ok=True)


def fake_keeper(state: str, error: str | None = None, *, age: float = 0) -> None:
    """Pretend a mount keeper runs in this container and reports ``state``."""
    lc.run_dir().mkdir(parents=True, exist_ok=True)
    lc.socket_path().write_text("")
    lc.status_file().write_text(
        json.dumps({"state": state, "error": error, "managed": True, "kind": "smb"})
    )
    if age:
        stamp = time.time() - age
        os.utime(lc.status_file(), (stamp, stamp))
    location.forget_state()


# --------------------------------------------------------------------------- validation


def test_a_share_location_is_cleaned_up():
    cfg = lc.validate(
        {
            "kind": "smb",
            "host": "\\\\nas.local\\",
            "share": "\\art\\anime\\",
            "username": "DOMAIN\\reader",
        }
    )
    assert cfg == {
        "kind": "smb",
        "mode": "ro",
        "host": "nas.local",
        "share": "art/anime",
        "version": "3.0",
        "username": "DOMAIN\\reader",
    }
    assert (
        lc.validate({"kind": "nfs", "host": "10.0.0.2", "export": "mnt/tank/art/"})["export"]
        == "/mnt/tank/art"
    )
    assert lc.validate({"kind": "folder", "folder": "/host/tank/art"})["folder"] == "tank/art"
    assert lc.describe(lc.validate({"kind": "smb", "host": "nas", "share": "art"})) == (
        "smb://nas/art"
    )


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "smb", "host": "nas,uid=0", "share": "art"},  # options smuggled in the host
        {"kind": "smb", "host": "nas", "share": "art\nx"},
        {"kind": "smb", "host": "nas", "share": "art", "username": "a,uid=0"},
        {"kind": "smb", "host": "nas", "share": "art", "version": "9"},
        {"kind": "smb", "host": "nas", "share": "../etc"},
        {"kind": "nfs", "host": "nas", "export": ""},
        {"kind": "folder", "folder": "tank/../../etc"},
        {"kind": "ftp", "host": "nas"},
        {"kind": "smb", "host": "nas", "share": "art", "mode": "wx"},
    ],
)
def test_locations_that_could_break_or_abuse_a_mount_are_refused(data):
    with pytest.raises(lc.ConfigError):
        lc.validate(data)


def test_a_password_with_a_line_break_is_refused():
    with pytest.raises(lc.ConfigError):
        lc.check_password("secret\nusername=root")


def test_saving_keeps_the_password_out_of_the_location_file():
    cfg = lc.save({"kind": "smb", "host": "nas", "share": "art", "username": "me"}, "pa,ss")
    assert lc.load() == cfg
    assert "pa,ss" not in lc.config_file().read_text()
    assert lc.load_password() == "pa,ss"
    assert lc.public(cfg)["has_password"] is True and "password" not in lc.public(cfg)
    lc.save({"kind": "smb", "host": "nas", "share": "art2", "username": "me"})  # blank: keep
    assert lc.load_password() == "pa,ss"
    lc.save({"kind": "nfs", "host": "nas", "export": "/art"})
    assert lc.load_password() == ""  # no stray secret for a location that needs none
    if sys.platform != "win32":
        lc.save({"kind": "smb", "host": "nas", "share": "art"}, "x")
        assert oct(lc.secret_file().stat().st_mode & 0o777) == "0o600"


def test_an_old_env_share_is_carried_over():
    seeded = lc.seed_from_env(
        {
            "NAS_HOST": "192.168.1.10",
            "SMB_SHARE": "art",
            "SMB_USERNAME": "reader",
            "SMB_PASSWORD": "pw",
            "SMB_VERSION": "3.1.1",
        }
    )
    assert seeded is not None
    cfg, password = seeded
    assert (cfg["kind"], cfg["host"], cfg["share"], cfg["version"], password) == (
        "smb",
        "192.168.1.10",
        "art",
        "3.1.1",
        "pw",
    )
    nfs = lc.seed_from_env({"NAS_HOST": "nas", "NFS_EXPORT": "/mnt/art"})
    assert nfs is not None and nfs[0]["kind"] == "nfs"
    assert lc.seed_from_env({}) is None
    assert lc.seed_from_env({"NAS_HOST": "bad host!", "SMB_SHARE": "art"}) is None


# --------------------------------------------------------------------------- mount commands


def test_smb_mounts_read_the_password_from_a_private_file_never_the_command_line(tmp_path):
    cfg = lc.validate({"kind": "smb", "host": "nas", "share": "art", "username": "WORK\\reader"})
    mounter = mountd.Mounter(cfg, "s3cr,et")
    cred = mounter._credentials(tmp_path)
    assert cred is not None
    assert cred.read_text().splitlines() == ["username=reader", "password=s3cr,et", "domain=WORK"]
    options = mounter._cifs_options(cred)
    assert "s3cr" not in options and f"credentials={cred}" in options
    assert ",ro," in options and "file_mode=0444" in options and "soft" in options
    rw = mountd.Mounter({**cfg, "mode": "rw"}, "")._cifs_options(None)
    assert rw.startswith("guest,") and "file_mode=0644" in rw


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("mount error(13): Permission denied", "user name or password"),
        ("mount error(2): No such file or directory", "share wasn't found on nas"),
        ("mount error(112): Host is down", "can't reach nas"),
        ("mount error(95): Operation not supported", "SMB version"),
        ("mount: /library: permission denied.", "user name or password"),
    ],
)
def test_mount_errors_are_explained(message, expected):
    cfg = {"kind": "smb", "host": "nas"}
    assert expected in mountd.friendly(cfg, message)


# --------------------------------------------------------------------------- the keeper


class FakeMounts:
    """A mount table, a NAS that can go away, and counters, standing in for the system."""

    def __init__(self, monkeypatch):
        self.stack: list[tuple[str, str]] = []
        self.nas_up = True
        self.mounts = 0
        self.unmounts = 0
        monkeypatch.setattr(mountd, "mounts_at", lambda target: list(self.stack))
        monkeypatch.setattr(mountd.Mounter, "mount", lambda m, target: self._mount(m, target))
        monkeypatch.setattr(mountd, "unmount", self._unmount)
        monkeypatch.setattr(mountd, "probe", self._probe)

    def _mount(self, mounter, target):
        self.mounts += 1
        if not self.nas_up:
            return "can't reach nas: is the NAS on, and is the address right?"
        self.stack.append(("cifs", "//nas/art"))
        return None

    def _unmount(self, target):
        self.unmounts += 1
        if self.stack:
            self.stack.pop()

    def _probe(self, path):
        return (True, True, None) if self.nas_up else (False, False, "the share stopped answering")


def test_the_keeper_mounts_notices_the_nas_leaving_and_mounts_again(monkeypatch):
    fake = FakeMounts(monkeypatch)
    keeper = mountd.Keeper(settings.library_path)
    keeper.step()
    assert keeper.status["state"] == "unconfigured" and fake.mounts == 0

    lc.save({"kind": "smb", "host": "nas", "share": "art", "username": "me"}, "pw")
    keeper.step()
    assert keeper.status["state"] == "online" and fake.mounts == 1
    assert json.loads(lc.status_file().read_text())["state"] == "online"

    fake.nas_up = False
    keeper.last_probe = 0  # due for a check
    keeper.step()
    assert keeper.status["state"] == "offline" and fake.stack == []
    keeper.step()  # backing off: no new attempt yet
    assert fake.mounts == 1

    fake.nas_up = True
    keeper.next_try = 0
    keeper.step()
    assert keeper.status["state"] == "online" and fake.mounts == 2


def test_a_new_location_replaces_the_old_mount(monkeypatch):
    fake = FakeMounts(monkeypatch)
    keeper = mountd.Keeper(settings.library_path)
    lc.save({"kind": "smb", "host": "nas", "share": "art"}, "")
    keeper.step()
    assert len(fake.stack) == 1
    time.sleep(0.01)
    lc.save({"kind": "smb", "host": "nas", "share": "other"}, "")
    os.utime(lc.config_file(), (time.time() + 5, time.time() + 5))  # coarse mtimes on Windows
    keeper.step()
    assert fake.unmounts == 1 and fake.mounts == 2 and len(fake.stack) == 1
    assert keeper.status["source"] == "smb://nas/other"


def test_a_location_docker_mounts_is_only_watched(monkeypatch):
    fake = FakeMounts(monkeypatch)
    keeper = mountd.Keeper(settings.library_path)
    lc.save({"kind": "docker"})
    keeper.step()
    assert keeper.status["state"] == "online" and fake.mounts == 0


def test_the_first_start_carries_over_an_env_share(monkeypatch):
    monkeypatch.setattr(mountd, "mounts_at", lambda target: [])
    for key, value in {
        "NAS_HOST": "nas",
        "SMB_SHARE": "art",
        "SMB_USERNAME": "me",
        "SMB_PASSWORD": "pw",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(os, "chown", lambda *a: None, raising=False)
    mountd.seed(settings.library_path)
    assert lc.load()["share"] == "art" and lc.load_password() == "pw"


def test_a_share_docker_already_mounts_is_seeded_as_docker(monkeypatch):
    monkeypatch.setattr(mountd, "mounts_at", lambda target: [("cifs", "//nas/art")])
    monkeypatch.setenv("NAS_HOST", "nas")
    monkeypatch.setenv("SMB_SHARE", "art")
    monkeypatch.setattr(os, "chown", lambda *a: None, raising=False)
    mountd.seed(settings.library_path)
    assert lc.load() == {"kind": "docker", "mode": "ro"}


def test_browsing_server_folders_stays_inside_host(monkeypatch, tmp_path):
    (tmp_path / "tank" / "art").mkdir(parents=True)
    (tmp_path / "tank" / ".zfs").mkdir()
    monkeypatch.setattr(lc, "HOST_ROOT", tmp_path)
    assert mountd.browse_host("")["folders"] == ["tank"]
    assert mountd.browse_host("tank")["folders"] == ["art"]  # hidden folders left out
    assert not mountd.browse_host("../..")["ok"]


# --------------------------------------------------------------------------- library state


def test_without_a_keeper_the_library_is_online_when_readable():
    state = location.library_state()
    assert state["state"] == "online" and state["managed"] is False


def test_the_keepers_report_decides_and_a_stale_one_is_ignored():
    fake_keeper("offline", "can't reach nas")
    assert location.library_state()["state"] == "offline"
    assert not location.library_online()
    fake_keeper("offline", age=lc.STATUS_STALE_SECONDS + 30)
    state = location.library_state()
    assert state["state"] == "online" and "stopped reporting" not in (state["error"] or "")


# --------------------------------------------------------------------------- offline safety


def _index(session, library, make_image, count=3):
    for i in range(count):
        make_image(f"set/p{i}.png", seed=i + 1)
    scan_mod.scan(session, root=library)
    session.commit()


def test_an_offline_nas_is_never_scanned_as_empty(session, library, make_image):
    _index(session, library, make_image)
    for child in (library / "set").iterdir():
        child.unlink()  # what an unmounted share looks like
    fake_keeper("offline", "can't reach nas")
    with pytest.raises(scan_mod.ScanOffline):
        scan_mod.scan(session, root=library)
    flags = {p.flag for p in session.query(ImagePath).all()}
    assert flags == {PathFlag.ok}


def test_a_scan_that_meets_an_offline_nas_waits_instead_of_failing(session, library):
    from app.tasks.handlers import handle_scan

    job = queue.enqueue(session, JobType.scan, {}, dedupe_key="scan")
    session.commit()
    claimed = queue.claim(session, [JobType.scan])
    assert claimed is not None and claimed.attempts == 1
    fake_keeper("offline", "can't reach nas")
    handle_scan(session, claimed)
    job = session.get(Job, claimed.id)
    assert job.status == JobStatus.pending and job.attempts == 0
    assert "offline" in (job.error or "").lower()


def test_while_offline_the_worker_only_runs_jobs_that_dont_read_pictures(session):
    from app.tasks.worker import Worker

    queue.enqueue(session, JobType.tag, {"image_id": 1})
    session.commit()
    fake_keeper("offline")
    worker = Worker()
    assert JobType.tag not in worker.claimable()
    assert JobType.stats in worker.claimable()
    assert worker.run_once() is False
    assert session.query(Job).one().status == JobStatus.pending


def test_a_read_error_while_offline_does_not_use_up_attempts(session):
    queue.enqueue(session, JobType.tag, {"image_id": 1})
    session.commit()
    claimed = queue.claim(session, [JobType.tag])
    fake_keeper("offline")
    assert queue.fail_or_wait(session, claimed, "cannot open file") is True
    assert claimed.status == JobStatus.pending and claimed.attempts == 0
    assert claimed.error.startswith("waiting for the NAS")

    lc.status_file().unlink()  # the NAS is back: a read error is the file's fault again
    lc.socket_path().unlink()
    location.forget_state()
    claimed.attempts = 1
    assert queue.fail_or_wait(session, claimed, "broken file") is False
    assert claimed.error == "broken file"


def test_files_say_offline_not_gone_while_the_nas_is_away(client, session, library, make_image):
    _index(session, library, make_image, count=1)
    image_id = session.query(ImagePath).one().image_id
    for child in (library / "set").iterdir():
        child.unlink()
    assert client.get(f"/api/images/{image_id}/file").status_code == 410
    fake_keeper("offline", "can't reach nas")
    response = client.get(f"/api/images/{image_id}/file")
    assert response.status_code == 503 and "offline" in response.json()["detail"].lower()


# --------------------------------------------------------------------------- API


def test_config_tells_the_page_whether_the_library_needs_setting_up(client):
    brief = client.get("/api/config").json()["library"]
    assert brief == {"state": "online", "managed": False, "since": None, "needs_setup": False}
    fake_keeper("unconfigured")
    assert client.get("/api/config").json()["library"]["needs_setup"] is True
    client.post("/api/library/setup/later")
    assert client.get("/api/config").json()["library"]["needs_setup"] is False


def test_without_a_keeper_only_the_docker_folder_can_be_chosen(client, library, make_image):
    make_image("one.png", seed=1)
    smb = {"config": {"kind": "smb", "host": "nas", "share": "art"}, "password": "x"}
    assert client.post("/api/library/test", json=smb).status_code == 409
    assert client.put("/api/library/setup", json=smb).status_code == 409
    tried = client.post("/api/library/test", json={"config": {"kind": "docker"}}).json()
    assert tried["ok"] is True and tried["sample"] == ["one.png"]
    saved = client.put("/api/library/setup", json={"config": {"kind": "docker"}}).json()
    assert saved["config"]["kind"] == "docker" and saved["managed"] is False


def test_a_bad_location_gets_a_clear_message(client):
    bad = {"config": {"kind": "smb", "host": "nas,uid=0", "share": "art"}}
    response = client.post("/api/library/test", json=bad)
    assert response.status_code == 422 and "NAS address" in response.json()["detail"]


def test_the_setup_page_never_returns_the_password(client):
    lc.save({"kind": "smb", "host": "nas", "share": "art", "username": "me"}, "hunter22")
    body = client.get("/api/library/setup").text
    assert "hunter22" not in body and '"has_password":true' in body.replace(" ", "")


def test_keeper_apply_and_stuck_probe_unmount(monkeypatch, tmp_path):
    import threading

    fake = FakeMounts(monkeypatch)
    keeper = mountd.Keeper(settings.library_path)
    lc.save({"kind": "smb", "host": "nas", "share": "art"}, "")

    t = threading.Thread(target=lambda: (time.sleep(0.05), keeper.step()), daemon=True)
    t.start()
    status = keeper.apply(wait=5.0)
    t.join(timeout=2.0)
    assert status["state"] == "online" and fake.mounts == 1

    # Stuck unmount inside probe cleanup must break instead of spinning forever.
    monkeypatch.setattr(lc, "run_dir", lambda: tmp_path)
    calls = {"mounts": 0}

    def fake_mounts_at(_p):
        calls["mounts"] += 1
        return [] if calls["mounts"] == 1 else [("cifs", "//nas/art")]

    monkeypatch.setattr(mountd, "mounts_at", fake_mounts_at)
    unmount_calls = 0

    def stuck_unmount(_p):
        nonlocal unmount_calls
        unmount_calls += 1

    monkeypatch.setattr(mountd, "unmount", stuck_unmount)
    monkeypatch.setattr(mountd.Mounter, "mount", lambda *_a: "mount failed")
    res = keeper.test({"kind": "smb", "host": "nas", "share": "art"}, "")
    assert res["ok"] is False and unmount_calls == 1

"""Behaviour that matters when the library lives on a NAS share."""

from __future__ import annotations

import shutil

import pytest
from sqlalchemy import select

from app.enums import PathFlag
from app.models import Image, ImagePath
from app.pipeline import scan as scan_mod
from app.settings import settings


def test_appledouble_and_nas_metadata_folders_are_not_indexed(make_image, session, library):
    make_image("art/real.png", seed=1)
    make_image("art/@eaDir/real.png/SYNOPHOTO_THUMB_M.jpg", seed=2)  # Synology thumbnails
    make_image("#recycle/deleted.png", seed=3)
    (library / "art" / "._real.png").write_bytes(b"\x00\x05\x16\x07 resource fork")
    stats = scan_mod.scan(session, root=library)
    session.commit()
    assert stats.new_images == 1
    assert stats.unreadable == 0
    assert stats.excluded >= 3


def test_scan_refuses_an_empty_mount_point(make_image, session, library):
    make_image("a/one.png", seed=1)
    scan_mod.scan(session, root=library)
    session.commit()
    shutil.rmtree(library / "a")  # looks exactly like an NFS export that did not mount

    with pytest.raises(scan_mod.ScanAborted):
        scan_mod.scan(session, root=library)
    flags = set(session.execute(select(ImagePath.flag)).scalars())
    assert flags == {PathFlag.ok}


def test_missing_library_path_aborts(session, tmp_path):
    with pytest.raises(scan_mod.ScanAborted):
        scan_mod.scan(session, root=tmp_path / "not-mounted")


def test_a_vanished_top_level_folder_is_not_flagged_missing(make_image, session, library):
    make_image("share1/a.png", seed=1)
    make_image("share2/b.png", seed=2)
    make_image("share2/c.png", seed=3)
    scan_mod.scan(session, root=library)
    session.commit()

    shutil.rmtree(library / "share2")  # one of two mounted shares dropped off
    stats = scan_mod.scan(session, root=library)
    session.commit()
    assert stats.missing == 0
    assert stats.missing_skipped == 2

    stats = scan_mod.scan(session, root=library, force_missing=True)
    session.commit()
    assert stats.missing == 2


def test_sentinel_file_is_required_when_configured(make_image, session, library, monkeypatch):
    make_image("a.png")
    monkeypatch.setattr(settings, "library_sentinel", ".artwork-board")
    with pytest.raises(scan_mod.ScanAborted):
        scan_mod.scan(session, root=library)
    (library / ".artwork-board").write_text("")
    assert scan_mod.scan(session, root=library).new_images == 1


def test_partial_scan_only_flags_inside_its_folder(make_image, session, library):
    make_image("x/a.png", seed=1)
    make_image("y/b.png", seed=2)
    scan_mod.scan(session, root=library)
    session.commit()
    (library / "x" / "a.png").unlink()
    make_image("x/new.png", seed=4)
    stats = scan_mod.scan(session, root=library / "x")
    session.commit()
    assert stats.missing == 1
    flags = dict(session.execute(select(ImagePath.path, ImagePath.flag)).all())
    assert flags[(library / "y" / "b.png").as_posix()] == PathFlag.ok


def test_moves_keep_identity(make_image, session, library):
    path = make_image("old/place.png", seed=5)
    scan_mod.scan(session, root=library)
    session.commit()
    image_id = session.execute(select(Image.id)).scalar_one()
    target = library / "new" / "place.png"
    target.parent.mkdir()
    path.rename(target)
    (library / "old").rmdir()
    make_image("old/other.png", seed=6)  # keep the old folder present so nothing is guarded
    stats = scan_mod.scan(session, root=library)
    session.commit()
    assert stats.moved == 1
    paths = dict(session.execute(select(ImagePath.path, ImagePath.image_id)).all())
    assert paths[target.as_posix()] == image_id


def test_scan_writes_grid_thumbnails_immediately(make_image, session, library):
    from app.pipeline.thumbs import thumb_path

    make_image("t.png", seed=3, size=(600, 300))
    scan_mod.scan(session, root=library)
    session.commit()
    image_id = session.execute(select(Image.id)).scalar_one()
    thumb = thumb_path(image_id, settings.thumb_size)
    assert thumb.is_file()
    from PIL import Image as PILImage

    with PILImage.open(thumb) as im:
        assert im.size == (256, 128)  # aspect ratio kept, never square-cropped


def test_scheduler_respects_the_scan_interval(session, monkeypatch):
    import datetime as dt

    from app.enums import JobStatus, JobType
    from app.models import Job
    from app.tasks.worker import schedule_periodic

    monkeypatch.setattr(settings, "scan_interval_minutes", 30)
    schedule_periodic(session)
    job = session.execute(select(Job).where(Job.type == JobType.scan)).scalar_one()
    job.status = JobStatus.done
    job.finished_at = dt.datetime.now(dt.UTC)
    session.commit()

    schedule_periodic(session)  # the old worker re-queued a full rescan every second
    pending = session.execute(
        select(Job).where(Job.type == JobType.scan, Job.status == JobStatus.pending)
    ).scalar_one()
    run_after = pending.run_after.replace(tzinfo=dt.UTC)
    assert run_after > dt.datetime.now(dt.UTC) + dt.timedelta(minutes=25)


def test_orphaned_jobs_are_requeued_but_owned_ones_are_not(session):
    """A recreated container has a new hostname; its predecessor's jobs must not stay stuck."""
    import datetime as dt
    import json
    import time

    from app.enums import JobStatus, JobType
    from app.models import Job, SettingKV
    from app.tasks.worker import reap_orphaned_jobs

    long_ago = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=10)
    owned = Job(type=JobType.scan, status=JobStatus.running, started_at=long_ago)
    orphan = Job(type=JobType.scan, status=JobStatus.running, started_at=long_ago)
    fresh = Job(type=JobType.tag, status=JobStatus.running, started_at=dt.datetime.now(dt.UTC))
    session.add_all([owned, orphan, fresh])
    session.flush()
    beats = {
        "worker_heartbeat:alive": {"ts": time.time(), "host": "alive", "jobs": [owned.id]},
        "worker_heartbeat:dead": {"ts": time.time() - 600, "host": "dead", "jobs": [orphan.id]},
    }
    for key, value in beats.items():
        session.add(SettingKV(key=key, value=json.dumps(value)))
    session.commit()

    assert reap_orphaned_jobs(session) == 1
    for job in (owned, orphan, fresh):
        session.refresh(job)
    assert owned.status == JobStatus.running  # a live worker says it is busy with it
    assert orphan.status == JobStatus.pending  # its worker is gone
    assert fresh.status == JobStatus.running  # claimed seconds ago, not in a heartbeat yet

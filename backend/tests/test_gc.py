"""Cache garbage collector tests."""

from __future__ import annotations

import datetime as dt
import os
import time
from pathlib import Path

from typer.testing import CliRunner

from app import cli
from app.enums import ClusterState, JobStatus, JobType, PathFlag
from app.models import Cluster, Detection, Image, ImagePath, Job
from app.pipeline import gc, thumbs
from app.settings import settings
from app.tasks import worker


def _write_blob(path: Path, size: int = 32, *, age_seconds: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if age_seconds is not None:
        ts = time.time() - age_seconds
        os.utime(path, (ts, ts))
    return path


def _add_image(
    session,
    sha: str,
    *,
    flag: PathFlag = PathFlag.ok,
    last_seen_days_ago: int = 0,
    trashed: bool = False,
) -> Image:
    now = dt.datetime.now(dt.UTC)
    img = Image(
        sha256=sha,
        width=100,
        height=100,
        format="png",
        trashed_at=now if trashed else None,
    )
    session.add(img)
    session.flush()
    session.add(
        ImagePath(
            image_id=img.id,
            path=f"/library/{sha}.png",
            flag=flag,
            last_seen_at=now - dt.timedelta(days=last_seen_days_ago),
        )
    )
    session.flush()
    return img


def test_gc_removes_orphans_stale_sizes_and_keeps_trashed_grid_thumb(
    session, tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "thumb_size", 256)
    monkeypatch.setattr(settings, "preview_size", 1280)

    active = _add_image(session, "active-1", flag=PathFlag.ok)
    trashed = _add_image(session, "trashed-1", flag=PathFlag.trashed, trashed=True)
    det = Detection(image_id=active.id, x=0.1, y=0.1, w=0.5, h=0.5)
    session.add(det)
    session.commit()

    keep_thumb = _write_blob(thumbs.thumb_path(active.id, 256), 40)
    keep_preview = _write_blob(thumbs.thumb_path(active.id, 1280), 80)
    stale_size = _write_blob(thumbs.thumb_path(active.id, 512), 60)
    orphan_thumb = _write_blob(thumbs.thumb_path(999_999, 256), 50)

    trashed_thumb = _write_blob(thumbs.thumb_path(trashed.id, 256), 45)
    trashed_preview = _write_blob(thumbs.thumb_path(trashed.id, 1280), 90)

    live_crop = _write_blob(thumbs.crop_path(active.id, det.id, 224), 30)
    bad_size_crop = _write_blob(thumbs.crop_path(active.id, det.id, 123), 25)
    legacy_crop = _write_blob(settings.crop_dir / f"{det.id % 1000:03d}" / f"{det.id}_224.jpg", 20)
    orphan_crop = _write_blob(thumbs.crop_path(999_999, 888_888, 224), 35)

    stats = gc.collect_garbage(session)
    session.commit()

    assert keep_thumb.is_file()
    assert keep_preview.is_file()
    assert not stale_size.exists()
    assert not orphan_thumb.exists()
    assert not orphan_thumb.parent.exists()  # empty shard pruned
    assert trashed_thumb.is_file()
    assert not trashed_preview.exists()
    assert live_crop.is_file()
    assert not bad_size_crop.exists()
    assert not legacy_crop.exists()
    assert not orphan_crop.exists()
    assert not orphan_crop.parent.exists()

    assert stats.thumbs_removed == 3
    assert stats.crops_removed == 3
    assert stats.empty_dirs_removed == 2
    assert stats.bytes_freed == 60 + 50 + 90 + 35 + 25 + 20


def test_gc_prunes_expired_missing_images_only(session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "gc_prune_missing_days", 7)

    old_missing = _add_image(session, "missing-old", flag=PathFlag.missing, last_seen_days_ago=10)
    recent_missing = _add_image(
        session, "missing-recent", flag=PathFlag.missing, last_seen_days_ago=2
    )
    active = _add_image(session, "ok-1", flag=PathFlag.ok, last_seen_days_ago=30)

    det_old = Detection(image_id=old_missing.id, x=0.1, y=0.1, w=0.5, h=0.5)
    det_recent = Detection(image_id=recent_missing.id, x=0.1, y=0.1, w=0.5, h=0.5)
    session.add_all([det_old, det_recent])
    session.commit()

    old_thumb = _write_blob(thumbs.thumb_path(old_missing.id, 256), 50)
    old_crop = _write_blob(thumbs.crop_path(old_missing.id, det_old.id, 224), 40)
    recent_thumb = _write_blob(thumbs.thumb_path(recent_missing.id, 256), 50)
    recent_crop = _write_blob(thumbs.crop_path(recent_missing.id, det_recent.id, 224), 40)
    active_thumb = _write_blob(thumbs.thumb_path(active.id, 256), 50)

    stats = gc.collect_garbage(session)
    session.commit()

    assert not old_thumb.exists()
    assert not old_crop.exists()
    assert recent_thumb.is_file()
    assert recent_crop.is_file()
    assert active_thumb.is_file()
    assert stats.thumbs_removed == 1
    assert stats.crops_removed == 1


def test_gc_evicts_oldest_previews_above_cap(session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "thumb_size", 256)
    monkeypatch.setattr(settings, "preview_size", 1280)
    monkeypatch.setattr(settings, "preview_cache_max_mb", 1)

    img1 = _add_image(session, "p1")
    img2 = _add_image(session, "p2")
    img3 = _add_image(session, "p3")
    session.commit()

    chunk = 600 * 1024  # 600 KiB each -> 1.8 MiB total > 1 MiB cap -> evicts oldest 2
    t1 = _write_blob(thumbs.thumb_path(img1.id, 256), 1024, age_seconds=9000)
    p1 = _write_blob(thumbs.thumb_path(img1.id, 1280), chunk, age_seconds=7200)
    p2 = _write_blob(thumbs.thumb_path(img2.id, 1280), chunk, age_seconds=3600)
    p3 = _write_blob(thumbs.thumb_path(img3.id, 1280), chunk, age_seconds=60)

    stats = gc.collect_garbage(session)
    session.commit()

    assert t1.is_file()  # grid thumbs are not subject to preview cap
    assert not p1.exists()
    assert not p2.exists()
    assert p3.is_file()
    assert stats.previews_evicted == 2
    assert stats.thumbs_bytes == 1024 + chunk


def test_gc_preserves_protected_cache_files_and_fresh_temps(session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    thumbs.ensure_dirs()

    session_key = _write_blob(settings.cache_dir / "session.key", 32, age_seconds=99_999)
    heartbeat = _write_blob(settings.cache_dir / "worker.heartbeat", 32, age_seconds=99_999)
    lib_cfg = _write_blob(settings.data_path / "library.json", 64, age_seconds=99_999)
    fresh_tmp = _write_blob(settings.thumb_dir / "001" / ".1_256.jpg.1.tmp", 20, age_seconds=60)
    stale_thumb_tmp = _write_blob(
        settings.thumb_dir / "001" / ".1_256.jpg.2.tmp", 20, age_seconds=7200
    )
    stale_cache_part = _write_blob(settings.cache_dir / "dl.part", 25, age_seconds=7200)

    stats = gc.collect_garbage(session)
    session.commit()

    assert session_key.is_file()
    assert heartbeat.is_file()
    assert lib_cfg.is_file()
    assert fresh_tmp.is_file()
    assert not stale_thumb_tmp.exists()
    assert not stale_cache_part.exists()
    assert stats.temp_removed == 2


def test_gc_dry_run_and_db_housekeeping(session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")

    empty_cluster = Cluster(size=0, state=ClusterState.new)
    active = _add_image(session, "cluster-owner")
    live_cluster = Cluster(size=1, state=ClusterState.new)
    session.add_all([empty_cluster, live_cluster])
    session.flush()
    session.add(
        Detection(image_id=active.id, cluster_id=live_cluster.id, x=0.1, y=0.1, w=0.3, h=0.3)
    )
    old_done = Job(
        type=JobType.stats,
        status=JobStatus.done,
        finished_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=14),
    )
    session.add(old_done)
    session.commit()

    orphan = _write_blob(thumbs.thumb_path(555, 256), 128)

    dry = gc.collect_garbage(session, dry_run=True)
    assert orphan.is_file()
    assert session.get(Cluster, empty_cluster.id) is not None
    assert session.get(Job, old_done.id) is not None
    assert dry.thumbs_removed == 1
    assert dry.empty_clusters_removed == 1
    assert dry.jobs_pruned == 1
    assert dry.bytes_freed == 128

    real = gc.collect_garbage(session, dry_run=False)
    session.commit()
    assert not orphan.exists()
    assert session.get(Cluster, empty_cluster.id) is None
    assert session.get(Cluster, live_cluster.id) is not None
    assert session.get(Job, old_done.id) is None
    assert real.thumbs_removed == 1
    assert real.empty_clusters_removed == 1
    assert real.jobs_pruned == 1


def test_gc_api_worker_schedule_and_cli(client, session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "gc_interval_minutes", 1440)

    # Periodic scheduling adds a future-dated gc job.
    worker.schedule_periodic(session)
    scheduled = session.query(Job).filter(Job.dedupe_key == "gc").one()
    assert scheduled.type == JobType.gc
    assert JobType.gc in worker.OFFLINE_SAFE

    # POST /api/gc pulls the pending job forward so it runs immediately.
    scheduled.run_after = dt.datetime.now(dt.UTC) + dt.timedelta(hours=12)
    session.commit()
    resp = client.post("/api/gc")
    assert resp.status_code == 200
    assert resp.json()["queued"] is True
    assert resp.json()["job"]["id"] == scheduled.id

    # Worker executes handle_gc and /api/system/info reports the summary.
    orphan = _write_blob(thumbs.thumb_path(777, 256), 99)
    ran = worker.Worker(types=[JobType.gc], name="test-gc").run_once()
    assert ran is True
    assert not orphan.exists()

    info = client.get("/api/system/info")
    assert info.status_code == 200
    assert info.json()["gc"]["thumbs_removed"] == 1
    assert info.json()["gc"]["bytes_freed"] == 99

    # Changing preview_size in settings automatically queues a cleanup pass.
    patch = client.put("/api/settings", json={"values": {"preview_size": 1024}})
    assert patch.status_code == 200
    assert patch.json()["jobs"]["gc"] is not None

    # CLI dry-run smoke check.
    _write_blob(thumbs.thumb_path(778, 256), 44)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["gc", "--dry-run"])
    assert res.exit_code == 0
    assert '"dry_run": true' in res.stdout
    assert '"thumbs_removed": 1' in res.stdout

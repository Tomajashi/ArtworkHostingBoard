"""Job queue: claiming, dedupe, retries and pause/resume."""

from __future__ import annotations

import datetime as dt

from app.enums import JobStatus, JobType
from app.pipeline import queue


def test_claim_respects_priority_then_age(session):
    queue.enqueue(session, JobType.tag, {"image_id": 1}, priority=40)
    queue.enqueue(session, JobType.scan, priority=10)
    queue.enqueue(session, JobType.embed, priority=10)
    session.commit()

    first = queue.claim(session)
    assert first is not None and first.type == JobType.scan
    assert first.status == JobStatus.running
    assert first.attempts == 1
    assert first.started_at is not None

    # Same priority as embed, but embed was created second.
    second = queue.claim(session)
    assert second is not None and second.type == JobType.embed

    third = queue.claim(session)
    assert third is not None and third.type == JobType.tag
    assert queue.claim(session) is None


def test_claim_can_be_filtered_by_type(session):
    queue.enqueue(session, JobType.tag, priority=1)
    queue.enqueue(session, JobType.cluster, priority=50)
    session.commit()

    job = queue.claim(session, types=[JobType.cluster])
    assert job is not None and job.type == JobType.cluster


def test_dedupe_key_collapses_duplicate_work(session):
    first = queue.enqueue(session, JobType.scan, dedupe_key="scan")
    assert first is not None
    session.commit()

    assert queue.enqueue(session, JobType.scan, dedupe_key="scan") is None
    assert session.query(queue.Job).count() == 1

    job = queue.claim(session)
    assert job is not None
    queue.complete(session, job)
    session.commit()

    # Once the previous job is finished, new work with the same key is allowed.
    assert queue.enqueue(session, JobType.scan, dedupe_key="scan") is not None


def test_run_after_delays_a_job(session):
    queue.enqueue(
        session,
        JobType.tag,
        run_after=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=30),
    )
    session.commit()
    assert queue.claim(session) is None


def test_failures_retry_with_backoff_then_give_up(session):
    job = queue.enqueue(session, JobType.tag, max_attempts=3)
    assert job is not None
    session.commit()

    for attempt in (1, 2):
        claimed = queue.claim(session)
        assert claimed is not None and claimed.id == job.id
        queue.fail(session, claimed, f"boom {attempt}")
        session.commit()

        assert job.status == JobStatus.pending
        assert job.run_after > dt.datetime.now(dt.UTC)
        assert queue.claim(session) is None  # still in backoff
        job.run_after = dt.datetime.now(dt.UTC)
        session.commit()

    claimed = queue.claim(session)
    assert claimed is not None
    queue.fail(session, claimed, "final")
    session.commit()

    assert job.status == JobStatus.failed
    assert job.attempts == 3
    assert job.error == "final"
    assert job.finished_at is not None


def test_progress_and_eta(session):
    job = queue.enqueue(session, JobType.scan)
    assert job is not None
    session.commit()

    queue.set_progress(session, job, done=25, total=100, elapsed=5.0, remaining=75)
    assert (job.progress_done, job.progress_total) == (25, 100)
    assert job.eta_seconds == 15.0


def test_enqueue_many_counts_new_jobs_only(session):
    created = queue.enqueue_many(
        session,
        [
            (JobType.tag, {"image_id": 1}, "tag:1"),
            (JobType.detect, {"image_id": 1}, "detect:1"),
        ],
    )
    session.commit()
    assert created == 2

    again = queue.enqueue_many(session, [(JobType.tag, {"image_id": 1}, "tag:1")])
    assert again == 0


def test_pause_resume_and_cancel(session):
    for n in range(3):
        queue.enqueue(session, JobType.tag, {"image_id": n}, dedupe_key=f"tag:{n}")
    session.commit()

    running = queue.claim(session)
    assert running is not None
    session.commit()

    assert queue.pause_all(session) == 2  # pending ones park; the running one finishes
    session.commit()
    assert queue.claim(session) is None

    assert queue.resume_all(session) == 2
    session.commit()
    assert queue.cancel_all(session) == 2
    session.commit()
    assert queue.claim(session) is None
    assert session.query(queue.Job).filter(queue.Job.status == JobStatus.cancelled).count() == 2
    assert session.query(queue.Job).filter(queue.Job.status == JobStatus.running).count() == 1


def test_retry_failed_skips_paused_dedupe_and_queue_lists_priority_asc(client, session):
    from app.models import Job

    paused = Job(
        type=JobType.tag,
        status=JobStatus.paused,
        dedupe_key="tag:99",
        priority=50,
    )
    failed_dup = Job(
        type=JobType.tag,
        status=JobStatus.failed,
        dedupe_key="tag:99",
        priority=50,
    )
    high_prio = Job(type=JobType.stats, status=JobStatus.pending, priority=10)
    low_prio = Job(type=JobType.gc, status=JobStatus.pending, priority=90)
    session.add_all([paused, failed_dup, low_prio, high_prio])
    session.commit()

    assert client.post("/api/queue/retry-failed").json()["retried"] == 0
    assert client.post("/api/queue/resume").status_code == 200

    items = client.get("/api/queue?status=pending").json()["items"]
    assert [it["priority"] for it in items] == sorted(it["priority"] for it in items)


def test_worker_heartbeat_reports_sibling_jobs_so_reaper_keeps_them(session, monkeypatch):
    import datetime as dt

    from app.tasks import handlers, worker

    j1 = queue.enqueue(session, JobType.tag, {"image_id": 1}, dedupe_key="tag:1")
    j2 = queue.enqueue(session, JobType.tag, {"image_id": 2}, dedupe_key="tag:2")
    j3 = queue.enqueue(session, JobType.tag, {"image_id": 3}, dedupe_key="tag:3")
    session.commit()

    # Backdate started_at past the 2*HEARTBEAT_SECONDS grace window.
    old_start = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=300)
    w = worker.Worker(types=[JobType.tag], name="test-batch")

    def fake_tag(s, job):
        assert int(job.id) == j1.id
        siblings = handlers.claim_more(s, JobType.tag, 5)
        assert {int(x.id) for x in siblings} == {j2.id, j3.id}
        for row in (job, *siblings):
            row.started_at = old_start
        s.commit()
        worker._write_heartbeat([w])
        reaped = worker.reap_orphaned_jobs(s, grace_seconds=60)
        assert reaped == 0
        for row in (job, *siblings):
            s.refresh(row)
            assert row.status == JobStatus.running

    monkeypatch.setitem(handlers.HANDLERS, JobType.tag.value, fake_tag)
    assert w.run_once() is True
    assert w.snapshot_owned_ids() == set()

"""Freed memory goes back to the OS after jobs, without slowing every small job down."""

from __future__ import annotations

import pytest

from app import memory


class FakeLibc:
    def __init__(self):
        self.calls = 0

    def malloc_trim(self, pad):
        self.calls += 1
        return 1


def test_release_trims_at_most_once_per_interval(monkeypatch):
    libc = FakeLibc()
    monkeypatch.setattr(memory, "_libc", libc)
    monkeypatch.setattr(memory, "_last", 0.0)
    clock = iter([100.0, 101.0, 106.0])
    monkeypatch.setattr(memory.time, "monotonic", lambda: next(clock))
    assert memory.release(min_interval=5.0) is True
    assert memory.release(min_interval=5.0) is False  # 1 s later: skipped
    assert memory.release(min_interval=5.0) is True  # 6 s later
    assert libc.calls == 2


def test_release_is_a_no_op_without_glibc(monkeypatch):
    monkeypatch.setattr(memory, "_libc", None)
    assert memory.release() is False
    assert memory.available() is False


def test_the_worker_releases_memory_even_when_a_job_fails(monkeypatch):
    from app.tasks.worker import Worker

    released = []
    monkeypatch.setattr(memory, "release", lambda *a, **k: released.append(True))

    def boom(session, job):
        raise RuntimeError("bad image")

    with pytest.raises(RuntimeError):
        Worker._handle(boom, None, None)
    Worker._handle(lambda session, job: None, None, None)
    assert released == [True, True]

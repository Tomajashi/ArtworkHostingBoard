"""Shared fixtures.

The suite runs on SQLite so it needs no Postgres. Environment variables are set
before any ``app`` import because settings are resolved (and cached) at import time.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

TMP = Path(tempfile.mkdtemp(prefix="board-tests-"))
for _sub in ("library", "data", "models", "export"):
    (TMP / _sub).mkdir(parents=True, exist_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{(TMP / 'test.db').as_posix()}"
os.environ["LIBRARY_PATH"] = str(TMP / "library")
os.environ["DATA_PATH"] = str(TMP / "data")
os.environ["MODELS_PATH"] = str(TMP / "models")
os.environ["EXPORT_PATH"] = str(TMP / "export")
# not created here: tests that need a video library make it (see test_videos.py)
os.environ["VIDEO_PATH"] = str(TMP / "videos")
os.environ["MOUNTD_RUN_DIR"] = str(TMP / "run")  # no mount keeper unless a test fakes one
os.environ["AUTH_MODE"] = "none"
os.environ["SCAN_INTERVAL_MINUTES"] = "0"
os.environ["ALLOW_DELETE"] = "false"
os.environ["VIDEO_CLIENT_PATH"] = ""
os.environ["LIBRARY_CLIENT_PATH"] = ""

from PIL import Image, ImageDraw  # noqa: E402

from app import models  # noqa: E402,F401 - registers mappers
from app.db import Base, SessionLocal, engine  # noqa: E402
from app.overrides import RUNTIME_KEYS  # noqa: E402
from app.settings import settings  # noqa: E402

LIBRARY = TMP / "library"

# Saved before any test can call apply_overrides: the settings object is a process-wide
# singleton, so the API settings endpoints would otherwise leak into later tests.
_BASE_SETTINGS = {key: getattr(settings, key) for key in RUNTIME_KEYS}


@pytest.fixture(autouse=True)
def settings_isolation():
    for key, value in _BASE_SETTINGS.items():
        setattr(settings, key, value)
    yield
    for key, value in _BASE_SETTINGS.items():
        setattr(settings, key, value)


@pytest.fixture(autouse=True)
def fresh_library_state():
    """The library state is cached for a moment; every test starts from a fresh look."""
    from app.pipeline import location

    location.forget_state()
    yield
    location.forget_state()


Base.metadata.create_all(engine)


@pytest.fixture(autouse=True)
def fresh_schema():
    """Each test starts from an empty schema (fast table wipe instead of drop/create)."""
    from app.api.deps import invalidate_password_cache

    invalidate_password_cache()
    with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
    yield


@pytest.fixture
def session():
    s = SessionLocal()
    try:
        yield s
    except BaseException:
        s.rollback()
        raise
    finally:
        s.close()


@pytest.fixture
def library():
    """The configured library directory, emptied for each test."""
    import shutil

    root = settings.library_path
    root.mkdir(parents=True, exist_ok=True)
    for child in root.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    return root


def _canvas(seed: int, size: tuple[int, int] = (64, 48)) -> Image.Image:
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for i in range(6):
        x = (seed * 7 + i * 11) % size[0]
        y = (seed * 5 + i * 13) % size[1]
        colour = ((seed * 37 + i * 60) % 255, (seed * 91 + i * 20) % 255, (i * 80) % 255)
        draw.rectangle([x, y, x + 9, y + 7], fill=colour)
    return img


@pytest.fixture
def make_image(library: Path):
    """Write a real image file into the library and return its path."""

    def factory(
        name: str,
        *,
        fmt: str | None = None,
        seed: int = 1,
        size: tuple[int, int] = (64, 48),
    ) -> Path:
        path = library / name
        path.parent.mkdir(parents=True, exist_ok=True)
        img = _canvas(seed, size)
        if fmt is None:
            img.save(path)
        else:
            img.save(path, format=fmt)
        return path

    return factory


@pytest.fixture
def client():
    """API client with the lifespan (schema creation) running."""
    from fastapi.testclient import TestClient

    import app.main as main

    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def finish_delete(client):
    """Run the worker's delete loop, then return the job report of a queued delete."""

    def run(response) -> dict:
        from app.enums import JobType
        from app.tasks.worker import Worker

        assert response.status_code == 200, response.text
        job = response.json()["job"]
        while Worker(types=[JobType.delete], ignore_pause=True).run_once():
            pass
        return client.get(f"/api/delete/jobs?ids={job}").json()["jobs"][0]

    return run

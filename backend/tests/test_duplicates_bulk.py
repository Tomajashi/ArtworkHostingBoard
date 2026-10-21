"""Duplicates in bulk: every group of a tab at once, keeping the recommended version."""

from __future__ import annotations

import pytest
from PIL import Image as PILImage
from PIL import ImageDraw
from sqlalchemy import select

from app.enums import JobType, TagCategory
from app.models import Image, ImagePath, Job
from app.pipeline import scan as scan_mod
from app.pipeline.tags import get_tag, set_manual_tag
from app.settings import settings
from app.tasks import handlers
from tests.test_duplicates import _dedup


@pytest.fixture
def deletable(monkeypatch):
    monkeypatch.setattr(settings, "allow_delete", True)


def _art(path, fmt, seed):
    """A distinct picture per seed (different pHash), saved as PNG or a re-encoded JPEG."""
    img = PILImage.new("RGB", (240, 320), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    for i in range(10):
        x = (seed * 53 + i * 37) % 200
        y = (seed * 29 + i * 61) % 280
        colour = ((seed * 70 + i * 25) % 255, (seed * 30 + i * 90) % 255, (i * 40) % 255)
        draw.rectangle([x, y, x + 40 + seed * 3, y + 30 + i * 2], fill=colour)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt, **({"quality": 70} if fmt == "JPEG" else {}))
    return path


@pytest.fixture
def two_groups(session, library):
    """Two different artworks, each saved as a PNG and a smaller JPEG copy."""
    files = {}
    for seed in (1, 7):
        files[seed] = (
            _art(library / f"art{seed}" / "original.png", "PNG", seed),
            _art(library / f"copies{seed}" / "copy.jpg", "JPEG", seed),
        )
    scan_mod.scan(session, root=library)
    session.commit()
    _dedup(session)
    ids = {p.path: p.image_id for p in session.execute(select(ImagePath)).scalars()}
    return {
        seed: (png, jpg, ids[png.as_posix()], ids[jpg.as_posix()])
        for seed, (png, jpg) in files.items()
    }


def test_summary_counts_what_delete_all_would_touch(client, two_groups):
    body = client.get("/api/duplicates/summary?kind=similar").json()
    assert (body["groups"], body["versions"]) == (2, 2)
    assert client.get("/api/duplicates/summary?kind=exact").status_code == 422


def test_delete_all_needs_confirmation_and_deleting_enabled(client, two_groups, monkeypatch):
    assert client.post("/api/duplicates/resolve-all", json={"kind": "similar"}).status_code == 422
    r = client.post("/api/duplicates/resolve-all", json={"kind": "similar", "confirm": True})
    assert r.status_code == 409 and "ALLOW_DELETE" in r.json()["detail"]


def test_delete_all_keeps_the_recommended_version_of_every_group(
    client, session, library, two_groups, deletable
):
    hat = get_tag(session, "hat", TagCategory.general)
    (_png, _jpg, png1, jpg1) = two_groups[1]
    set_manual_tag(session, jpg1, hat)  # a human tag on the copy that goes
    session.commit()

    r = client.post("/api/duplicates/resolve-all", json={"kind": "similar", "confirm": True})
    assert r.status_code == 200, r.text
    assert r.json()["queued"] and (r.json()["groups"], r.json()["versions"]) == (2, 2)
    job = session.execute(select(Job).where(Job.type == JobType.resolve_duplicates)).scalar_one()
    handlers.handle_resolve_duplicates(session, job)
    session.commit()

    for png, jpg, png_id, _jpg_id in two_groups.values():
        assert png.is_file() and not jpg.exists()  # lossless PNG kept, JPEG copy trashed
        trashed = library / settings.trash_dir / jpg.relative_to(library)
        assert trashed.is_file()
        session.expire_all()
        assert session.get(Image, png_id).dup_group is None  # nothing left to compare
    assert client.get("/api/duplicates?kind=similar").json()["total"] == 0
    assert client.get("/api/search?q=hat").json()["items"][0]["id"] == png1  # tag carried over
    assert session.get(Job, job.id).status.value == "done"

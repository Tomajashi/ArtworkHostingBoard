"""Scanner, hashing and thumbnail pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from sqlalchemy import select

from app.enums import JobType, PathFlag
from app.models import Image, ImagePath, Job
from app.pipeline import scan as scan_mod
from app.pipeline.hashing import ImageReadError, is_supported, probe, to_signed64
from app.pipeline.thumbs import build_thumbs, thumb_path


def test_is_supported_only_accepts_image_extensions():
    assert is_supported(Path("a.PNG"))
    assert is_supported(Path("a.webp"))
    assert not is_supported(Path("a.txt"))
    assert not is_supported(Path("archive.zip"))


def test_probe_reports_metadata_and_stable_hashes(make_image):
    path = make_image("one.png", size=(80, 60), seed=3)
    first = probe(path)
    second = probe(path)

    assert (first.width, first.height) == (80, 60)
    assert first.fmt == "png"
    assert first.size_bytes == path.stat().st_size
    assert len(first.sha256) == 64
    assert first == second
    assert first.phash_int == to_signed64(int(first.phash, 16))
    # Must stay inside the signed 64-bit range both backends can bind.
    assert -(2**63) <= first.phash_int < 2**63


def test_identical_bytes_hash_identically(make_image):
    a = make_image("a.png", seed=9)
    b = a.parent / "copy.png"
    shutil.copyfile(a, b)
    assert probe(a).sha256 == probe(b).sha256
    assert probe(a).phash_int == probe(b).phash_int


def test_different_images_get_different_perceptual_hashes(make_image):
    a = probe(make_image("a.png", seed=1))
    b = probe(make_image("b.png", seed=57))
    assert a.phash_int != b.phash_int


def test_probe_rejects_unreadable_file(library):
    bad = library / "broken.png"
    bad.write_bytes(b"not really a png")
    with pytest.raises(ImageReadError):
        probe(bad)


def test_thumbs_are_generated_under_data_and_idempotent(make_image):
    src = make_image("thumb.png", seed=11, size=(300, 200))
    made = build_thumbs(src, 4242, sizes=(64, 128))
    assert len(made) == 2
    for path in made:
        assert path.exists()
        assert path.stat().st_size > 0
    assert made[0] == thumb_path(4242, 64)

    before = made[0].stat().st_mtime_ns
    again = build_thumbs(src, 4242, sizes=(64, 128))
    assert again == made
    assert again[0].stat().st_mtime_ns == before


def test_scan_indexes_new_files_and_queues_work(make_image, session, library):
    for n in range(3):
        make_image(f"pixiv/{n}.png", seed=n + 1)

    stats = scan_mod.scan(session, root=library)
    session.commit()

    assert stats.walked == 3
    assert stats.new_images == 3
    assert stats.unreadable == 0
    assert session.query(Image).count() == 3
    assert session.query(ImagePath).count() == 3

    # one job per new file: the tag stage also finds the people (one read of the file)
    assert {job.type for job in session.query(Job).all()} == {JobType.tag}
    assert session.query(Job).count() == 3


def test_rescan_without_changes_is_a_no_op(make_image, session, library):
    make_image("a.png", seed=1)
    make_image("nested/b.png", seed=2)
    scan_mod.scan(session, root=library)
    session.commit()
    first_ids = sorted(session.execute(select(Image.id)).scalars())

    stats = scan_mod.scan(session, root=library)
    session.commit()

    assert stats.new_images == 0
    assert stats.rehashed == 0
    assert stats.unchanged == 2
    assert sorted(session.execute(select(Image.id)).scalars()) == first_ids


def test_duplicate_content_reuses_the_existing_image(make_image, session, library):
    src = make_image("original.png", seed=4)
    scan_mod.scan(session, root=library)
    session.commit()

    shutil.copyfile(src, src.parent / "copy.png")
    stats = scan_mod.scan(session, root=library)
    session.commit()

    assert stats.new_images == 0
    assert stats.moved == 1
    assert session.query(Image).count() == 1
    assert session.query(ImagePath).count() == 2


def test_deleted_files_are_flagged_not_removed(make_image, session, library):
    keep = make_image("keep.png", seed=1)
    gone = make_image("gone.png", seed=2)
    scan_mod.scan(session, root=library)
    session.commit()
    assert session.query(Image).count() == 2

    gone.unlink()
    stats = scan_mod.scan(session, root=library)
    session.commit()

    assert stats.missing == 1
    assert session.query(Image).count() == 2
    flags = dict(session.execute(select(ImagePath.path, ImagePath.flag)).all())
    assert flags[gone.as_posix()] == PathFlag.missing
    assert flags[keep.as_posix()] == PathFlag.ok


def test_unreadable_files_are_reported_and_skipped(make_image, session, library):
    make_image("good.png", seed=1)
    (library / "bad.png").write_bytes(b"corrupt")

    stats = scan_mod.scan(session, root=library)
    session.commit()

    assert stats.new_images == 1
    assert stats.unreadable == 1
    assert stats.errors
    assert session.query(Image).count() == 1


def test_numpy_phash_matches_golden_imagehash_values():
    import numpy as np
    from PIL import Image as PilImage
    from PIL import ImageDraw

    from app.pipeline.hashing import phash_image

    xx, yy = np.meshgrid(np.arange(64), np.arange(64))
    arr_h = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    arr_d = ((xx + yy) * 2).astype(np.uint8)
    cb = (((xx // 8) + (yy // 8)) % 2 * 255).astype(np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    ns = PilImage.new("RGB", (120, 37), (20, 40, 80))
    ImageDraw.Draw(ns).rectangle([10, 5, 90, 30], fill=(220, 190, 50))

    cases = [
        (PilImage.new("RGB", (64, 64), (128, 128, 128)), "8000000000000000"),
        (
            PilImage.fromarray(np.stack([arr_h, arr_h, arr_h], axis=-1), "RGB"),
            "8000000000000000",
        ),
        (
            PilImage.fromarray(np.stack([arr_d, arr_d // 2, 255 - arr_d], axis=-1), "RGB"),
            "aa79fc70e4698346",
        ),
        (PilImage.fromarray(np.stack([cb, cb, cb], axis=-1), "RGB"), "8000000000000000"),
        (PilImage.fromarray(noise, "RGB"), "89a9b7f849966c0b"),
        (ns, "d0d02fd02f2d2d2f"),
    ]
    for img, expected in cases:
        assert phash_image(img) == expected


def test_cached_thumb_and_crop_skip_db_and_sort_by_primary_path(
    client, session, make_image, library, monkeypatch
):
    from app.api import routes_library
    from app.pipeline import thumbs
    from app.settings import settings

    make_image("b.png", seed=1)
    p_a = make_image("a.png", seed=2)
    scan_mod.scan(session, root=library)
    session.commit()

    # sort:name uses non-null primary_path directly
    hits = client.get("/api/search?q=sort:name").json()["items"]
    assert [Path(h["path"]).name for h in hits] == ["a.png", "b.png"]

    # Prime cached thumb + crop files
    img_id = hits[0]["id"]
    build = thumbs.build_thumbs(p_a, img_id, (settings.thumb_size,))
    assert build
    thumbs.crop_path(img_id, 999, 224).parent.mkdir(parents=True, exist_ok=True)
    thumbs.crop_path(img_id, 999, 224).write_bytes(b"\xff\xd8\xff\xd9")

    def boom():
        raise AssertionError("DB session should not open on cached thumbnail/crop hit")

    monkeypatch.setattr(routes_library, "SessionLocal", boom)
    assert client.get(f"/thumbs/{img_id}/{settings.thumb_size}").status_code == 200
    assert client.get(f"/thumbs/{img_id}/crop/999?size=224").status_code == 200

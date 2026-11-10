"""Duplicate review: grouping, keep/trash, restore, empty, and the safety switches."""

from __future__ import annotations

import shutil

import pytest
from PIL import Image as PILImage
from sqlalchemy import select

from app.enums import JobType, PathFlag, TagCategory
from app.models import Image, ImagePath
from app.pipeline import queue
from app.pipeline import scan as scan_mod
from app.pipeline.tags import get_tag, set_manual_tag
from app.settings import settings
from app.tasks.handlers import handle_dedup


@pytest.fixture
def deletable(monkeypatch):
    monkeypatch.setattr(settings, "allow_delete", True)


def _artwork(path, fmt):
    img = PILImage.new("RGB", (240, 320), (250, 250, 250))
    for i in range(12):
        img.paste((40 + i * 15, 90, 200 - i * 10), (20 * i, 15 * i, 20 * i + 60, 15 * i + 90))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt, **({"quality": 70} if fmt == "JPEG" else {}))
    return path


def _dedup(session):
    job = queue.enqueue(session, JobType.dedup, {})
    session.commit()
    handle_dedup(session, job)


@pytest.fixture
def pair(session, library):
    """The same artwork twice: a PNG original and a smaller re-encoded JPEG."""
    png = _artwork(library / "a" / "art.png", "PNG")
    jpg = _artwork(library / "b" / "art_copy.jpg", "JPEG")
    scan_mod.scan(session, root=library)
    session.commit()
    _dedup(session)
    by_path = {p.path: p.image_id for p in session.execute(select(ImagePath)).scalars()}
    return png, jpg, by_path[png.as_posix()], by_path[jpg.as_posix()]


def test_similar_versions_are_grouped_with_the_png_recommended(client, pair):
    _png, _jpg, png_id, jpg_id = pair
    body = client.get("/api/duplicates?kind=similar").json()
    assert body["total"] == 1
    items = body["groups"][0]["items"]
    assert {i["id"] for i in items} == {png_id, jpg_id}
    best = next(i for i in items if i["recommended"])
    assert best["id"] == png_id  # same pixels, lossless wins
    assert body["delete"]["enabled"] is False  # off until ALLOW_DELETE=true


def test_delete_is_refused_while_disabled(client, pair):
    _png, jpg, png_id, jpg_id = pair
    r = client.post("/api/duplicates/resolve", json={"keep": png_id, "trash_images": [jpg_id]})
    assert r.status_code == 409 and "ALLOW_DELETE" in r.json()["detail"]
    assert jpg.is_file()


def test_keep_one_trash_the_other_then_restore(
    client, session, library, pair, deletable, finish_delete
):
    png, jpg, png_id, jpg_id = pair
    hat = get_tag(session, "hat", TagCategory.general)
    set_manual_tag(session, jpg_id, hat)
    session.get(Image, jpg_id).favorite = True
    session.commit()

    r = client.post("/api/duplicates/resolve", json={"keep": png_id, "trash_images": [jpg_id]})
    assert r.status_code == 200, r.text
    assert jpg.is_file()  # hidden now, moved by the worker
    assert client.get("/api/duplicates").json()["total"] == 0
    result = finish_delete(r)["result"]
    assert result["trashed_images"] == 1 and result["merged_tags"] == 1
    trashed = library / settings.trash_dir / "b" / "art_copy.jpg"
    assert not jpg.exists() and trashed.is_file() and png.is_file()

    # the kept version inherited the manual tag and the favourite
    assert client.get("/api/search?q=hat").json()["total"] == 1
    assert client.get("/api/search?q=fav:true").json()["items"][0]["id"] == png_id
    # the trashed one is hidden from browsing but findable explicitly
    ids = {i["id"] for i in client.get("/api/search").json()["items"]}
    assert ids == {png_id}
    assert client.get("/api/search?q=trashed:true").json()["items"][0]["id"] == jpg_id
    assert client.get("/api/duplicates").json()["total"] == 0

    # a rescan neither re-imports the trash folder nor flags anything missing
    stats = scan_mod.scan(session, root=library)
    session.commit()
    assert stats.new_images == 0 and stats.missing == 0

    assert client.post(f"/api/trash/{jpg_id}/restore").json()["restored"] == 1
    assert jpg.is_file() and not trashed.exists()
    assert {i["id"] for i in client.get("/api/search").json()["items"]} == {png_id, jpg_id}


def test_empty_trash_deletes_for_good(client, session, library, pair, deletable, finish_delete):
    _png, jpg, png_id, jpg_id = pair
    finish_delete(
        client.post("/api/duplicates/resolve", json={"keep": png_id, "trash_images": [jpg_id]})
    )
    assert client.get("/api/trash").json()["total"] == 1
    assert client.post("/api/trash/empty", json={}).status_code == 422  # needs confirm
    r = client.post("/api/trash/empty", json={"confirm": True})
    assert r.json() == {"deleted_files": 1, "removed_images": 1, "errors": []}
    assert session.get(Image, jpg_id) is None
    assert not (library / settings.trash_dir / "b" / "art_copy.jpg").exists()
    assert client.get("/api/trash").json()["total"] == 0


def test_identical_copies_delete_one_path_but_never_the_last(
    client, session, library, deletable, finish_delete
):
    original = _artwork(library / "x" / "pic.png", "PNG")
    copy = library / "y" / "pic.png"
    copy.parent.mkdir()
    shutil.copyfile(original, copy)
    scan_mod.scan(session, root=library)
    session.commit()

    body = client.get("/api/duplicates?kind=exact").json()
    assert body["total"] == 1
    paths = body["groups"][0]["items"][0]["paths"]
    assert len(paths) == 2
    victim = next(p for p in paths if p["path"].endswith("y/pic.png"))
    keeper = next(p for p in paths if p is not victim)

    r = client.post("/api/duplicates/resolve", json={"trash_paths": [victim["id"]]})
    assert finish_delete(r)["result"]["trashed_paths"] == 1
    assert not copy.exists() and original.exists()
    assert client.get("/api/search").json()["total"] == 1  # the artwork is still there

    r = client.post("/api/duplicates/resolve", json={"trash_paths": [keeper["id"]]})
    assert "last copy" in finish_delete(r)["result"]["errors"][0]
    assert original.exists()


def test_keep_all_dismisses_the_group_for_good(client, session, pair):
    _png, _jpg, png_id, jpg_id = pair
    assert client.post("/api/duplicates/keep-all", json={"image_ids": [png_id, jpg_id]}).is_success
    assert client.get("/api/duplicates").json()["total"] == 0
    _dedup(session)  # regrouping respects the decision
    assert client.get("/api/duplicates").json()["total"] == 0


def test_trash_never_escapes_the_library(session, library, deletable):
    from app.pipeline.trash import TrashError, trash_path_row

    outside = ImagePath(image_id=1, path=(library.parent / "elsewhere.png").as_posix())
    with pytest.raises(TrashError):
        trash_path_row(session, outside, None)
    assert PathFlag.trashed.value == "trashed"


def test_variant_sets_are_not_offered_as_same_image(client, session, library):
    """Same base art with a changed region (e.g. an expression edit) is a variant."""
    from app.pipeline.dedup import popcount64  # noqa: F401 - module import sanity

    base = _artwork(library / "set" / "01.png", "PNG")
    with PILImage.open(base) as img:
        edited = img.copy()
    edited.paste((230, 40, 60), (100, 120, 140, 160))  # a small, clearly different area
    edited.save(library / "set" / "02.png")
    resaved = library / "set" / "01_resaved.jpg"
    with PILImage.open(base) as img:
        img.convert("RGB").save(resaved, quality=80)
    scan_mod.scan(session, root=library)
    session.commit()
    _dedup(session)

    ids = {
        p.path.rsplit("/", 1)[-1]: p.image_id for p in session.execute(select(ImagePath)).scalars()
    }
    same = client.get("/api/duplicates?kind=similar").json()
    variants = client.get("/api/duplicates?kind=variants").json()
    same_ids = [{i["id"] for i in g["items"]} for g in same["groups"]]
    variant_ids = [{i["id"] for i in g["items"]} for g in variants["groups"]]
    assert same_ids == [{ids["01.png"], ids["01_resaved.jpg"]}]  # a re-save is the same image
    assert any(ids["02.png"] in g for g in variant_ids)  # the edit is only a variant
    assert all(ids["02.png"] not in g for g in same_ids)

    r = client.get(f"/api/duplicates/diff?a={ids['01.png']}&b={ids['02.png']}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    with PILImage.open(__import__("io").BytesIO(r.content)) as heat:
        px = heat.convert("RGB").getpixel((120 * heat.width // 240, 140 * heat.height // 320))
    assert px[0] > 150 and px[1] < 120  # the edited area is painted red


def test_same_image_groups_need_every_pair_to_match():
    """A~B and B~C but A!~C must not become one deletable group of three."""
    from app.pipeline.dedup import _complete_linkage

    assert _complete_linkage([1, 2, 3], {(1, 2), (2, 3)}) == [[1, 2]]
    assert _complete_linkage([1, 2, 3], {(1, 2), (2, 3), (1, 3)}) == [[1, 2, 3]]

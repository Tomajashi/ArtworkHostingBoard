"""Image series: detection from filenames and sidecars, ordering, and the hand edits."""

from __future__ import annotations

import datetime as dt
import json
import os

import pytest
from sqlalchemy import create_engine, inspect, select

from app.db import BACKEND_ROOT, Base
from app.enums import JobType, SeriesKind, SeriesMemberStatus
from app.models import Image, ImagePath, Job, Series, SeriesImage
from app.pipeline import queue
from app.pipeline import scan as scan_mod
from app.pipeline.series import Picture, name_page, propose, sidecar_page
from app.pipeline.trash import merge_metadata
from app.tasks.handlers import handle_scan, handle_series

# --------------------------------------------------------------------------- filenames


@pytest.mark.parametrize(
    ("filename", "key", "page"),
    [
        ("12345678_p0.png", "pixiv 12345678", 0),
        ("12345678_p12_master1200.jpg", "pixiv 12345678", 12),
        ("1234567890123456789_2.jpg", "1234567890123456789", 2),  # gallery-dl twitter
        ("name 01.png", "name", 1),
        ("Name_02.jpg", "name", 2),
        ("my comic - page 7.png", "my comic", 7),
        ("page12.png", "page", 12),
        ("003.jpg", "", 3),
    ],
)
def test_filenames_with_a_page_number(filename, key, page):
    parsed = name_page(filename)
    assert parsed is not None
    assert (parsed.key, parsed.page) == (key, page)


@pytest.mark.parametrize(
    "filename",
    [
        "IMG_0001.jpg",  # camera numbering
        "image1.png",  # generic download names
        "Untitled-3.png",
        "image (2).png",  # a second download, not page 2
        "sketch_v2.png",  # versions are variants, not pages
        "art alt1.png",
        "2024-05-01.png",  # dates
        "Screenshot 2024-05-01 120301.png",
        "4567891.png",  # a booru post id
        "cover.png",
    ],
)
def test_names_that_are_not_pages(filename):
    assert name_page(filename) is None


def pics(folder: str, names: list[str], mtimes: list[float] | None = None) -> list[Picture]:
    return [
        Picture(image_id=i + 1, path=f"{folder}/{name}", mtime=(mtimes or [0.0] * len(names))[i])
        for i, name in enumerate(names)
    ]


def members(proposals, pictures) -> list[list[str]]:
    names = {p.image_id: p.name for p in pictures}
    return [[names[i] for i in p.members] for p in proposals]


def test_pixiv_pages_group_per_post_in_page_order():
    a, b, c = "81111111", "82222222", "83333333"
    pictures = pics(
        "/lib/pixiv",
        [f"{a}_p10.png", f"{a}_p2.png", f"{a}_p0.png", f"{b}_p1.jpg", f"{b}_p0.jpg", f"{c}_p0.png"],
    )
    proposals = propose("/lib/pixiv", pictures)
    assert members(proposals, pictures) == [
        [f"{a}_p0.png", f"{a}_p2.png", f"{a}_p10.png"],  # a post id: gaps are fine
        [f"{b}_p0.jpg", f"{b}_p1.jpg"],
    ]  # c has a single page: not a series
    assert proposals[0].title == f"pixiv {a}"
    assert proposals[0].key != proposals[1].key


def test_numbered_names_need_mostly_consecutive_pages():
    dense = pics("/lib/c", ["ch 1.png", "ch 2.png", "ch 4.png"])
    assert members(propose("/lib/c", dense), dense) == [["ch 1.png", "ch 2.png", "ch 4.png"]]
    sparse = pics("/lib/c", ["walk 3.png", "walk 40.png"])
    assert propose("/lib/c", sparse) == []


def test_bare_numbers_only_when_zero_padded():
    padded = pics("/lib/comic", ["03.jpg", "01.jpg", "02.jpg"])
    proposal = propose("/lib/comic", padded)
    assert members(proposal, padded) == [["01.jpg", "02.jpg", "03.jpg"]]
    assert proposal[0].title == "comic"  # the folder names a bare-number series
    unpadded = pics("/lib/misc", ["1.jpg", "2.jpg", "3.jpg"])
    assert propose("/lib/misc", unpadded) == []


def test_same_page_twice_is_ordered_by_mtime_then_name():
    pictures = pics("/lib/s", ["set 02.png", "set 01.png", "set 01.jpg"], [10.0, 50.0, 20.0])
    assert members(propose("/lib/s", pictures), pictures) == [
        ["set 01.jpg", "set 01.png", "set 02.png"]
    ]


def test_unrelated_and_generic_names_make_no_series():
    pictures = pics(
        "/lib/dl",
        ["IMG_0001.jpg", "IMG_0002.jpg", "image (1).png", "image (2).png", "a_v1.png", "a_v2.png"],
    )
    assert propose("/lib/dl", pictures) == []


def test_two_copies_of_one_image_count_once():
    pictures = [
        Picture(1, "/lib/x/p 01.png", 0.0),
        Picture(1, "/lib/x/p 01 copy.png", 0.0),
        Picture(2, "/lib/x/p 02.png", 0.0),
    ]
    assert [p.members for p in propose("/lib/x", pictures)] == [[1, 2]]


# --------------------------------------------------------------------------- sidecars


def test_sidecar_page_fields():
    twitter = {"category": "twitter", "tweet_id": 99, "num": 2, "count": 3}
    assert sidecar_page(twitter).key == "twitter:99"
    assert sidecar_page(twitter).page == 2
    pixiv = {"category": "pixiv", "id": 5, "num": 0, "page_count": 2, "title": "  My  comic "}
    assert sidecar_page(pixiv).title == "My comic"
    assert sidecar_page({"category": "twitter", "tweet_id": 1, "num": 1, "count": 1}) is None
    assert sidecar_page({"category": "danbooru", "id": 1234, "md5": "x"}) is None  # no page


def test_sidecars_link_pictures_whose_names_say_nothing():
    pictures = pics("/lib/tw", ["xa.jpg", "qb.jpg", "mc.jpg", "lone.jpg"], [3.0, 1.0, 2.0, 0.0])
    sidecars = {
        1: {"category": "twitter", "tweet_id": 7, "num": 3, "count": 3},
        2: {"category": "twitter", "tweet_id": 7, "num": 1, "count": 3},
        3: {"category": "twitter", "tweet_id": 7, "num": 2, "count": 3},
        4: {"category": "twitter", "tweet_id": 8, "num": 1, "count": 1},
    }
    proposals = propose("/lib/tw", pictures, sidecars)
    assert members(proposals, pictures) == [["qb.jpg", "mc.jpg", "xa.jpg"]]


# --------------------------------------------------------------------------- the job


def run_detection(session, *, everything: bool = False) -> None:
    session.expire_all()  # the worker starts each job with a fresh session
    job = queue.enqueue(session, JobType.series, {"all": everything})
    session.commit()
    handle_series(session, job)


def ids_by_name(session) -> dict[str, int]:
    return {
        p.path.rsplit("/", 1)[-1]: p.image_id for p in session.execute(select(ImagePath)).scalars()
    }


def series_order(session, series_id: int) -> list[int]:
    return [
        r.image_id
        for r in session.execute(
            select(SeriesImage)
            .where(
                SeriesImage.series_id == series_id,
                SeriesImage.status == SeriesMemberStatus.member,
            )
            .order_by(SeriesImage.position)
        ).scalars()
    ]


@pytest.fixture
def comic(session, library, make_image):
    """A 3-page Pixiv post and an unrelated picture, scanned."""
    for seed, name in enumerate(["55555_p1.png", "55555_p0.png", "55555_p2.png", "other.png"], 1):
        make_image(f"pixiv/{name}", seed=seed)
    scan_mod.scan(session, root=library)
    session.commit()
    return ids_by_name(session)


def test_a_scan_with_new_pictures_queues_series_detection(session, library, make_image):
    make_image("a/one.png", seed=3)
    job = queue.enqueue(session, JobType.scan, {})
    session.commit()
    handle_scan(session, job)
    queued = session.execute(select(Job).where(Job.type == JobType.series)).scalars().all()
    assert [j.dedupe_key for j in queued] == ["series"]


def test_detection_creates_one_series_in_page_order(session, comic):
    run_detection(session)
    series = session.execute(select(Series)).scalars().all()
    assert len(series) == 1
    assert series[0].kind == SeriesKind.auto and series[0].title == "pixiv 55555"
    assert series_order(session, series[0].id) == [
        comic["55555_p0.png"],
        comic["55555_p1.png"],
        comic["55555_p2.png"],
    ]
    run_detection(session, everything=True)  # running again changes nothing
    assert session.execute(select(Series)).scalars().all() == series
    assert session.query(SeriesImage).count() == 3


def test_gallery_dl_sidecars_order_a_post(session, library, make_image):
    for seed, (name, num) in enumerate([("b.jpg", 2), ("c.jpg", 0), ("a.jpg", 1)], 1):
        path = make_image(f"tw/{name}", seed=seed)
        meta = {"category": "pixiv", "id": 42, "num": num, "page_count": 3, "title": "Rain"}
        path.with_name(name + ".json").write_text(json.dumps(meta), encoding="utf-8")
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session)
    ids = ids_by_name(session)
    series = session.execute(select(Series)).scalar_one()
    assert series.title == "Rain"
    assert series_order(session, series.id) == [ids["c.jpg"], ids["a.jpg"], ids["b.jpg"]]


def test_pages_without_a_number_fall_back_to_file_mtime(session, library, make_image):
    for seed, (name, mtime) in enumerate([("set 02.png", 100), ("set 02.jpg", 50)], 1):
        path = make_image(f"m/{name}", seed=seed)
        os.utime(path, (mtime, mtime))
    make_image("m/set 01.png", seed=9)
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session)
    ids = ids_by_name(session)
    series = session.execute(select(Series)).scalar_one()
    assert series_order(session, series.id) == [
        ids["set 01.png"],
        ids["set 02.jpg"],
        ids["set 02.png"],
    ]


def test_later_pages_are_added_to_the_series(session, library, make_image, comic):
    run_detection(session)
    make_image("pixiv/55555_p3.png", seed=20)
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session)  # only folders with new files are looked at
    ids = ids_by_name(session)
    series = session.execute(select(Series)).scalar_one()
    assert series_order(session, series.id)[-1] == ids["55555_p3.png"]
    assert len(series_order(session, series.id)) == 4


def test_series_never_span_folders(session, library, make_image):
    make_image("a/777_p0.png", seed=1)
    make_image("b/777_p1.png", seed=2)
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session)
    assert session.query(Series).count() == 0


# --------------------------------------------------------------------------- API


def the_series(session) -> Series:
    return session.execute(select(Series)).scalar_one()


def test_image_detail_names_the_series_with_position_and_size(client, session, comic):
    run_detection(session)
    series = the_series(session)
    body = client.get(f"/api/images/{comic['55555_p1.png']}?similar=false").json()
    assert body["series"] == {"id": series.id, "title": "pixiv 55555", "position": 2, "size": 3}
    other = client.get(f"/api/images/{comic['other.png']}?similar=false").json()
    assert other["series"] is None


def test_read_a_series_in_order(client, session, comic):
    run_detection(session)
    series = the_series(session)
    body = client.get(f"/api/series/{series.id}").json()
    assert body["size"] == 3 and body["kind"] == "auto" and body["removed"] == []
    assert [i["id"] for i in body["images"]] == [
        comic["55555_p0.png"],
        comic["55555_p1.png"],
        comic["55555_p2.png"],
    ]
    assert client.get("/api/series/9999").status_code == 404


def test_reorder_keeps_the_order_through_detection(client, session, library, make_image, comic):
    run_detection(session)
    series = the_series(session)
    p0, p1, p2 = comic["55555_p0.png"], comic["55555_p1.png"], comic["55555_p2.png"]

    bad = client.put(f"/api/series/{series.id}/order", json={"image_ids": [p2, p0]})
    assert bad.status_code == 400  # every page, exactly once
    r = client.put(f"/api/series/{series.id}/order", json={"image_ids": [p2, p0, p1]})
    assert r.status_code == 200, r.text
    assert [i["id"] for i in r.json()["images"]] == [p2, p0, p1]
    assert r.json()["custom_order"] is True

    make_image("pixiv/55555_p3.png", seed=30)
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session, everything=True)
    session.expire_all()
    assert series_order(session, series.id) == [p2, p0, p1, ids_by_name(session)["55555_p3.png"]]


def test_removed_pictures_stay_out(client, session, comic):
    run_detection(session)
    series = the_series(session)
    p0, p1, p2 = comic["55555_p0.png"], comic["55555_p1.png"], comic["55555_p2.png"]
    r = client.post(f"/api/series/{series.id}/images/remove", json={"image_ids": [p1]})
    assert r.status_code == 200, r.text
    assert [i["id"] for i in r.json()["images"]] == [p0, p2]
    assert [i["id"] for i in r.json()["removed"]] == [p1]
    assert client.get(f"/api/images/{p1}?similar=false").json()["series"] is None
    assert client.get(f"/api/images/{p2}?similar=false").json()["series"]["position"] == 2

    run_detection(session, everything=True)  # like a rejected tag: never added back
    session.expire_all()
    assert series_order(session, series.id) == [p0, p2]

    back = client.post(f"/api/series/{series.id}/images", json={"image_ids": [p1]})
    assert [i["id"] for i in back.json()["images"]] == [p0, p2, p1]
    assert back.json()["removed"] == []


def test_rename(client, session, comic):
    run_detection(session)
    series = the_series(session)
    r = client.patch(f"/api/series/{series.id}", json={"title": "  Chapter one "})
    assert r.json()["title"] == "Chapter one"
    run_detection(session, everything=True)  # detection never renames
    session.expire_all()
    assert the_series(session).title == "Chapter one"
    assert client.patch(f"/api/series/{series.id}", json={"title": ""}).status_code == 422


def test_make_a_series_from_a_selection(client, session, library, make_image, comic):
    run_detection(session)
    auto = the_series(session)
    for seed, name in enumerate(["x page 2.png", "x page 1.png"], 40):
        path = make_image(f"loose/{name}", seed=seed)
        os.utime(path, (2e9, 2e9))  # newer than the comic's pages
    scan_mod.scan(session, root=library)
    session.commit()
    ids = ids_by_name(session)
    picked = [ids["x page 2.png"], comic["55555_p2.png"], ids["x page 1.png"]]

    r = client.post("/api/series", json={"image_ids": picked})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["kind"] == "manual" and body["title"] == "x"
    # ordered like detection would: page number, then mtime (555_p2 is the older page 2)
    assert [i["id"] for i in body["images"]] == [
        ids["x page 1.png"],
        comic["55555_p2.png"],
        ids["x page 2.png"],
    ]
    # 555_p2 moved: its old series remembers it as removed
    session.expire_all()
    assert series_order(session, auto.id) == [comic["55555_p0.png"], comic["55555_p1.png"]]
    assert client.get(f"/api/series/{auto.id}").json()["removed"][0]["id"] == comic["55555_p2.png"]
    assert client.post("/api/series", json={"image_ids": [ids["x page 1.png"]]}).status_code == 422
    assert (
        client.post("/api/series", json={"image_ids": [ids["x page 1.png"], 99999]}).status_code
        == 400
    )


def test_dissolving_a_detected_series_keeps_it_from_coming_back(client, session, comic):
    run_detection(session)
    series = the_series(session)
    assert client.delete(f"/api/series/{series.id}").status_code == 204
    run_detection(session, everything=True)
    session.expire_all()
    assert session.query(Series).count() == 1
    assert series_order(session, series.id) == []
    assert client.get(f"/api/images/{comic['55555_p0.png']}?similar=false").json()["series"] is None


def test_dissolving_a_hand_made_series_deletes_it(client, session, comic):
    r = client.post("/api/series", json={"image_ids": [comic["other.png"], comic["55555_p0.png"]]})
    sid = r.json()["id"]
    assert client.delete(f"/api/series/{sid}").status_code == 204
    assert client.get(f"/api/series/{sid}").status_code == 404
    assert session.query(SeriesImage).count() == 0


def test_trashed_pages_are_left_out_of_size_and_position(client, session, comic):
    run_detection(session)
    image = session.get(Image, comic["55555_p0.png"])
    image.trashed_at = dt.datetime.now(dt.UTC)
    session.commit()
    body = client.get(f"/api/images/{comic['55555_p2.png']}?similar=false").json()
    assert body["series"]["position"] == 2 and body["series"]["size"] == 2


def test_the_kept_duplicate_takes_the_deleted_copys_page(session, comic):
    run_detection(session)
    series = the_series(session)
    copy = Image(sha256="kept-version", width=10, height=10, format="png")
    session.add(copy)
    session.flush()
    merge_metadata(session, session.get(Image, comic["55555_p1.png"]), copy)
    session.commit()
    assert series_order(session, series.id) == [
        comic["55555_p0.png"],
        copy.id,
        comic["55555_p2.png"],
    ]


def test_queue_detection_from_the_api(client):
    r = client.post("/api/series/detect?all=true")
    assert r.json()["queued"] is True and r.json()["job"]["type"] == "series"
    assert client.post("/api/series/detect").json()["queued"] is False  # one at a time


def test_bulk_assign_characters_to_series_and_selected_pages(client, session, comic):
    from app.enums import TagCategory, TagSource, TagStatus
    from app.models import ImageTag, Tag

    run_detection(session)
    series = the_series(session)
    p0, p1, p2 = comic["55555_p0.png"], comic["55555_p1.png"], comic["55555_p2.png"]

    # Assign two characters to the whole series
    r = client.post(
        f"/api/series/{series.id}/characters",
        json={"characters": ["Rem (Re:Zero)", "Ram (Re:Zero)"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["images"] == 3
    assert body["applied"] == 6
    assert [c["name"] for c in body["characters"]] == ["rem_(re:zero)", "ram_(re:zero)"]

    session.expire_all()
    rem_tag = session.execute(
        select(Tag).where(Tag.name == "rem_(re:zero)", Tag.category == TagCategory.character)
    ).scalar_one()
    rem_links = (
        session.execute(select(ImageTag).where(ImageTag.tag_id == rem_tag.id)).scalars().all()
    )
    assert {row.image_id for row in rem_links} == {p0, p1, p2}
    assert all(
        row.source == TagSource.manual and row.status == TagStatus.confirmed for row in rem_links
    )

    # Assign another character to only selected pages of the series
    r2 = client.post(
        f"/api/series/{series.id}/characters",
        json={"characters": ["Emilia"], "image_ids": [p0, p2]},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["images"] == 2
    assert r2.json()["applied"] == 2
    emilia_tag = session.execute(
        select(Tag).where(Tag.name == "emilia", Tag.category == TagCategory.character)
    ).scalar_one()
    emilia_ids = set(
        session.execute(select(ImageTag.image_id).where(ImageTag.tag_id == emilia_tag.id)).scalars()
    )
    assert emilia_ids == {p0, p2}

    # Bulk assign across multiple series via /api/series/bulk/characters
    r3 = client.post(
        "/api/series/bulk/characters",
        json={"series_ids": [series.id], "characters": ["Beatrice"]},
    )
    assert r3.status_code == 200, r3.text
    assert r3.json()["images"] == 3
    assert r3.json()["series"] == 1
    assert r3.json()["applied"] == 3

    # GET /api/series/{id} lists characters already on the series with page counts
    detail = client.get(f"/api/series/{series.id}").json()
    assert [(c["name"], c["count"]) for c in detail["characters"]] == [
        ("beatrice", 3),
        ("ram_(re:zero)", 3),
        ("rem_(re:zero)", 3),
        ("emilia", 2),
    ]

    # Remove one character from the whole series
    rem_remove = client.post(
        f"/api/series/{series.id}/characters/remove",
        json={"tag_ids": [rem_tag.id]},
    )
    assert rem_remove.status_code == 200, rem_remove.text
    assert rem_remove.json()["images"] == 3
    after = client.get(f"/api/series/{series.id}").json()
    assert "rem_(re:zero)" not in [c["name"] for c in after["characters"]]
    session.expire_all()
    rem_rows = (
        session.execute(select(ImageTag).where(ImageTag.tag_id == rem_tag.id)).scalars().all()
    )
    assert all(row.status == TagStatus.rejected for row in rem_rows)

    # Blank names return 400; missing series returns 404
    assert (
        client.post(f"/api/series/{series.id}/characters", json={"characters": ["   "]}).status_code
        == 400
    )
    assert (
        client.post("/api/series/999999/characters", json={"characters": ["Alice"]}).status_code
        == 404
    )


# --------------------------------------------------------------------------- migration


def test_migration_adds_the_series_tables_to_an_existing_database(tmp_path):
    from alembic import command
    from alembic.config import Config

    engine = create_engine(f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
    old = [t for name, t in Base.metadata.tables.items() if not name.startswith("series")]
    Base.metadata.create_all(engine, tables=old)
    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "migrations"))
    cfg.attributes["configure_logger"] = False
    with engine.connect() as conn:
        cfg.attributes["connection"] = conn
        command.stamp(cfg, "0005_videos")
        command.upgrade(cfg, "head")
        conn.commit()
    found = inspect(engine)
    assert {"series", "series_images"} <= set(found.get_table_names())
    assert "uq_series_images_member" in {i["name"] for i in found.get_indexes("series_images")}
    engine.dispose()

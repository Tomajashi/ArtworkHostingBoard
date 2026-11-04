"""Browsing series: the series list, the badge data on grid cards, and the pages: filter."""

from __future__ import annotations

import datetime as dt

import pytest

from app.models import Image
from app.pipeline import scan as scan_mod
from tests.test_series import ids_by_name, run_detection


@pytest.fixture
def shelf(session, library, make_image):
    """A 3-page Pixiv post, a 2-page comic, and a loose picture; detected."""
    names = [
        "post/77_p0.png",
        "post/77_p1.png",
        "post/77_p2.png",
        "comic/page 01.png",
        "comic/page 02.png",
        "loose/other.png",
    ]
    for seed, name in enumerate(names, 1):
        make_image(name, seed=seed)
    scan_mod.scan(session, root=library)
    session.commit()
    run_detection(session)
    session.commit()
    return ids_by_name(session)


def test_the_series_list_shows_each_series_with_its_first_page(client, shelf):
    body = client.get("/api/series").json()
    assert body["total"] == 2
    biggest, smaller = body["items"]  # most pages first
    assert biggest["size"] == 3 and biggest["cover"]["id"] == shelf["77_p0.png"]
    assert smaller["size"] == 2 and smaller["cover"]["id"] == shelf["page 01.png"]
    titles = [i["title"] for i in client.get("/api/series?sort=title").json()["items"]]
    assert titles == sorted(titles, key=str.lower) and len(titles) == 2
    found = client.get("/api/series", params={"q": biggest["title"][:3]}).json()
    assert biggest["id"] in [i["id"] for i in found["items"]]
    assert client.get("/api/series?limit=1&offset=1").json()["items"][0]["id"] == smaller["id"]


def test_a_series_whose_pages_went_to_the_trash_leaves_the_list(client, session, shelf):
    for name in ("page 01.png", "page 02.png"):
        session.get(Image, shelf[name]).trashed_at = dt.datetime.now(dt.UTC)
    session.commit()
    body = client.get("/api/series").json()
    assert body["total"] == 1 and body["items"][0]["size"] == 3


def test_grid_cards_know_their_series_page(client, shelf):
    items = {i["id"]: i for i in client.get("/api/search?q=&limit=50").json()["items"]}
    assert items[shelf["77_p1.png"]]["series"]["position"] == 2
    assert items[shelf["77_p1.png"]]["series"]["size"] == 3
    assert items[shelf["page 02.png"]]["series"]["position"] == 2
    assert items[shelf["other.png"]]["series"] is None


def test_pages_filter_finds_pictures_in_a_series(client, shelf):
    inside = {i["id"] for i in client.get("/api/search?q=pages:yes&limit=50").json()["items"]}
    outside = {i["id"] for i in client.get("/api/search?q=pages:no&limit=50").json()["items"]}
    assert inside == {
        shelf[n] for n in ("77_p0.png", "77_p1.png", "77_p2.png", "page 01.png", "page 02.png")
    }
    assert outside == {shelf["other.png"]}

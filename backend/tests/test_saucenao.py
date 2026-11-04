"""SauceNAO reverse search: opt-in, consent, rating guard, parsing, refusals, caching."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

from app.models import Image, ImagePath, ReverseSearch
from app.pipeline import saucenao, thumbs
from app.settings import settings

KEY = "test-key-0123456789abcdef"
THUMB = b"\xff\xd8\xff\xe0 pretend jpeg"

ANSWER = {
    "header": {
        "user_id": "4242",
        "account_type": "1",
        "short_limit": "4",
        "long_limit": "100",
        "short_remaining": 3,
        "long_remaining": 99,
        "status": 0,
        "results_requested": 8,
        "results_returned": 3,
        "minimum_similarity": 52,
    },
    "results": [
        {
            "header": {
                "similarity": "61.28",
                "thumbnail": "https://img3.saucenao.com/a.jpg",
                "index_id": 5,
                "index_name": "Index #5: Pixiv Images - 7058030_s.jpg",
                "hidden": 0,
            },
            "data": {
                "ext_urls": ["https://www.pixiv.net/artworks/7058030"],
                "title": "a weak match",
                "pixiv_id": 7058030,
                "member_name": "someone",
                "member_id": 42,
            },
        },
        {
            "header": {
                "similarity": "93.50",
                "thumbnail": "https://img1.saucenao.com/b.jpg",
                "index_id": 9,
                "index_name": "Index #9: Danbooru - b.jpg",
                "hidden": 0,
            },
            "data": {
                "ext_urls": ["https://danbooru.donmai.us/post/show/1", "javascript:alert(1)"],
                "creator": ["artist_a", "artist_b"],
                "material": "re:zero",
                "characters": "rem (re:zero)",
                "source": "https://i.pximg.net/img/1.png",
            },
        },
        {
            "header": {
                "similarity": "70.1",
                "thumbnail": "javascript:alert(2)",
                "index_id": 99,
                "index_name": "Index #99: Brand New - c.jpg",
                "hidden": 1,
            },
            "data": {"author_name": "x", "author_url": "https://example.com/x"},
        },
    ],
}


@pytest.fixture
def sauce(monkeypatch):
    """SauceNAO switched on with a key, answering from ``reply`` and recording each call."""
    calls: list[httpx.Request] = []
    reply = SimpleNamespace(status=200, json=ANSWER, text=None, headers={}, error=None)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if reply.error is not None:
            raise reply.error
        if reply.text is not None:
            return httpx.Response(reply.status, text=reply.text, headers=reply.headers)
        return httpx.Response(reply.status, json=reply.json, headers=reply.headers)

    monkeypatch.setattr(saucenao, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(settings, "saucenao_enabled", True)
    monkeypatch.setattr(settings, "saucenao_api_key", KEY)
    return SimpleNamespace(calls=calls, reply=reply)


def picture(session, n: int = 1, *, rating="general", tagged=True, media_kind="image") -> int:
    """An image row with its grid thumbnail already cached (no library file needed)."""
    image = Image(
        sha256=f"sauce-{n}",
        width=100,
        height=100,
        format="png",
        rating=rating,
        tag_model="wd-test" if tagged else None,
        media_kind=media_kind,
    )
    session.add(image)
    session.flush()
    session.add(ImagePath(image_id=image.id, path=f"/library/{n}.png"))
    session.commit()
    path = thumbs.thumb_path(image.id, settings.thumb_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(THUMB)
    return image.id


def consent(client) -> None:
    assert client.post("/api/saucenao/consent").status_code == 200


def test_status_reports_the_setup_but_never_the_key(client, sauce):
    body = client.get("/api/saucenao/status")
    assert body.status_code == 200
    data = body.json()
    assert data["enabled"] is True
    assert data["key_configured"] is True
    assert data["consented_at"] is None
    assert data["max_rating"] == "sensitive"
    assert data["min_similarity"] == 80.0
    assert KEY not in body.text


def test_search_is_refused_while_switched_off(client, session, sauce, monkeypatch):
    monkeypatch.setattr(settings, "saucenao_enabled", False)
    image_id = picture(session)
    consent(client)
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 409
    assert resp.json()["kind"] == "disabled"
    assert sauce.calls == []


def test_search_needs_a_key(client, session, sauce, monkeypatch):
    monkeypatch.setattr(settings, "saucenao_api_key", "  ")
    image_id = picture(session)
    consent(client)
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 409
    assert resp.json()["kind"] == "no_key"
    assert sauce.calls == []


def test_search_needs_consent_once(client, session, sauce):
    image_id = picture(session)
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 409
    assert resp.json()["kind"] == "consent"
    assert sauce.calls == []

    consent(client)
    assert client.get("/api/saucenao/status").json()["consented_at"]
    assert client.post(f"/api/images/{image_id}/saucenao").status_code == 200
    assert len(sauce.calls) == 1


def test_search_uploads_the_thumbnail_and_stores_parsed_matches(client, session, sauce):
    image_id = picture(session)
    consent(client)
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 200

    (request,) = sauce.calls
    assert request.method == "POST"
    assert request.url.host == "saucenao.com"
    assert request.url.params["output_type"] == "2"
    assert request.url.params["api_key"] == KEY
    assert THUMB in request.content  # the cached grid thumbnail, nothing bigger

    data = resp.json()
    assert data["status"] == "ok"
    assert KEY not in resp.text
    best, middle, weak = data["results"]
    assert [r["similarity"] for r in data["results"]] == [93.5, 70.1, 61.28]
    assert best["index"] == "Danbooru"
    assert best["author"] == "artist_a, artist_b"
    assert best["characters"] == "rem (re:zero)"
    assert best["material"] == "re:zero"
    # http(s) links only; a link in `source` joins the others
    assert best["urls"] == [
        "https://danbooru.donmai.us/post/show/1",
        "https://i.pximg.net/img/1.png",
    ]
    assert middle["index"] == "Brand New"  # unknown index: name cleaned of the file name
    assert middle["thumbnail"] is None
    assert middle["hidden"] is True
    assert middle["author_url"] == "https://example.com/x"
    assert weak["index"] == "pixiv"
    assert weak["author"] == "someone"
    assert weak["author_url"] == "https://www.pixiv.net/users/42"
    assert data["top_similarity"] == 93.5

    status = client.get("/api/saucenao/status").json()
    assert status["quota"]["long_limit"] == 100
    assert status["quota"]["long_remaining"] == 99
    assert status["quota"]["short_remaining"] == 3


def test_a_cached_result_is_reused_until_searched_again(client, session, sauce):
    image_id = picture(session)
    assert client.get(f"/api/images/{image_id}/saucenao").json()["status"] == "none"
    consent(client)
    client.post(f"/api/images/{image_id}/saucenao")
    assert client.get(f"/api/images/{image_id}/saucenao").json()["status"] == "ok"

    assert client.post(f"/api/images/{image_id}/saucenao").status_code == 200
    assert len(sauce.calls) == 1  # served from the cache

    sauce.reply.json = {**ANSWER, "results": []}
    again = client.post(f"/api/images/{image_id}/saucenao?refresh=true").json()
    assert len(sauce.calls) == 2
    assert again["results"] == []
    assert again["top_similarity"] is None
    rows = session.execute(select(ReverseSearch)).scalars().all()
    assert len(rows) == 1


def test_rating_ceiling_untagged_pictures_and_videos_are_never_uploaded(client, session, sauce):
    explicit = picture(session, 1, rating="explicit")
    untagged = picture(session, 2, tagged=False)
    video = picture(session, 3, media_kind="video")
    consent(client)
    for image_id in (explicit, untagged, video):
        resp = client.post(f"/api/images/{image_id}/saucenao")
        assert resp.status_code == 403, resp.text
        assert resp.json()["kind"] == "not_allowed"
    assert sauce.calls == []

    put = client.put("/api/settings", json={"values": {"saucenao_max_rating": "explicit"}})
    assert put.json()["applied"] == {"saucenao_max_rating": "explicit"}
    assert client.post(f"/api/images/{explicit}/saucenao").status_code == 200
    assert len(sauce.calls) == 1


def test_a_cloudflare_challenge_starts_a_cool_down(client, session, sauce):
    image_id = picture(session)
    consent(client)
    sauce.reply.status = 403
    sauce.reply.text = "<!DOCTYPE html><title>Just a moment...</title>"
    sauce.reply.headers = {"cf-mitigated": "challenge", "content-type": "text/html"}
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 503
    assert resp.json()["kind"] == "blocked"

    again = client.post(f"/api/images/{image_id}/saucenao")
    assert again.status_code == 429
    assert again.json()["kind"] == "cooling_down"
    assert int(again.headers["Retry-After"]) > 0
    assert len(sauce.calls) == 1  # no second upload while cooling down
    assert client.get("/api/saucenao/status").json()["cooldown"]["kind"] == "blocked"


def test_a_rejected_key_is_reported_without_a_cool_down(client, session, sauce):
    image_id = picture(session)
    consent(client)
    sauce.reply.status = 403
    sauce.reply.json = {"header": {"user_id": 0, "status": -2, "message": "Invalid API key"}}
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 502
    assert resp.json()["kind"] == "bad_key"
    assert client.get("/api/saucenao/status").json()["cooldown"] is None


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("Daily Search Limit Exceeded. 4242, your IP has exceeded the daily limit.", "daily_limit"),
        ("Search Rate Too High. Your IP has exceeded the basic account's limit.", "rate_limited"),
    ],
)
def test_rate_limits_are_told_apart(client, session, sauce, message, kind):
    image_id = picture(session)
    consent(client)
    sauce.reply.status = 429
    sauce.reply.json = {"header": {"user_id": "4242", "status": 2, "message": message}}
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 429
    assert resp.json()["kind"] == kind
    assert client.get("/api/saucenao/status").json()["cooldown"]["kind"] == kind


def test_a_picture_saucenao_cannot_use_is_reported(client, session, sauce):
    image_id = picture(session)
    consent(client)
    sauce.reply.json = {"header": {"user_id": "4242", "status": -3, "message": "Image too small"}}
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 422
    assert resp.json() == {"detail": "Image too small", "kind": "bad_image", "retry_after": None}
    assert client.get(f"/api/images/{image_id}/saucenao").json()["status"] == "none"


def test_a_network_error_never_leaks_the_key(client, session, sauce):
    image_id = picture(session)
    consent(client)
    sauce.reply.error = httpx.ConnectError(f"cannot reach https://saucenao.com/?api_key={KEY}")
    resp = client.post(f"/api/images/{image_id}/saucenao")
    assert resp.status_code == 502
    assert resp.json()["kind"] == "unavailable"
    assert KEY not in resp.text


def test_the_thumbnail_is_built_from_the_source_when_missing(client, session, sauce, make_image):
    source = make_image("art/one.png", size=(600, 400))
    image = Image(sha256="sauce-src", width=600, height=400, format="png", tag_model="wd-test")
    session.add(image)
    session.flush()
    session.add(ImagePath(image_id=image.id, path=str(source)))
    session.commit()
    consent(client)
    assert client.post(f"/api/images/{image.id}/saucenao").status_code == 200
    (request,) = sauce.calls
    thumb = thumbs.thumb_path(image.id, settings.thumb_size)
    assert thumb.is_file()
    assert thumb.read_bytes() in request.content


def test_results_go_with_their_image(client, session, sauce):
    image_id = picture(session)
    consent(client)
    client.post(f"/api/images/{image_id}/saucenao")
    session.delete(session.get(Image, image_id))
    session.commit()
    assert session.execute(select(ReverseSearch)).scalars().all() == []

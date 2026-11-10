"""SauceNAO reverse search: opt-in, consent, rating guard, parsing, refusals, caching."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select

from app.enums import JobStatus, JobType, TagCategory
from app.models import Image, ImagePath, Job, ReverseSearch, SettingKV, TagAlias
from app.pipeline import saucenao, thumbs
from app.pipeline.tags import get_tag, set_manual_tag
from app.settings import settings
from app.tasks.worker import Worker, build_workers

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


# --------------------------------------------------------------------------- selections


def searched_before(session, image_id: int, top: float | None = 93.5) -> None:
    session.add(ReverseSearch(image_id=image_id, provider="saucenao", top_similarity=top))
    session.commit()


def jobs(session) -> list[Job]:
    session.expire_all()
    return (
        session.execute(select(Job).where(Job.type == JobType.saucenao).order_by(Job.id))
        .scalars()
        .all()
    )


def run_saucenao_worker() -> bool:
    return Worker(types=[JobType.saucenao]).run_once()


def queue_pictures(client, session, n: int) -> list[int]:
    ids = [picture(session, 100 + i) for i in range(n)]
    resp = client.post("/api/bulk/saucenao", json={"image_ids": ids, "confirm": True})
    assert resp.json()["queued"] == n
    return ids


def test_a_selection_preview_counts_without_queuing(client, session, sauce):
    ok = [picture(session, n) for n in (1, 2, 3)]
    explicit = picture(session, 4, rating="explicit")
    done = picture(session, 5)
    searched_before(session, done)
    resp = client.post("/api/bulk/saucenao", json={"image_ids": [*ok, explicit, done, 9999, ok[0]]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["send"] == 3
    assert data["queued"] == 0
    assert data["skipped"] == {
        "not_allowed": 1,
        "searched": 1,
        "queued": 0,
        "over_limit": 0,
        "missing": 1,
    }
    assert data["already_searched"] == 1
    assert data["estimate_seconds"] == 30  # 3 searches fit one 30-second window
    assert jobs(session) == []
    assert sauce.calls == []
    assert client.get("/api/saucenao/status").json()["consented_at"] is None


def test_confirming_a_selection_queues_one_search_per_picture(client, session, sauce):
    ids = [picture(session, n) for n in (1, 2, 3)]
    resp = client.post("/api/bulk/saucenao", json={"image_ids": ids, "confirm": True})
    assert resp.json()["queued"] == 3
    queued = jobs(session)
    assert [j.payload["image_id"] for j in queued] == ids
    assert {j.dedupe_key for j in queued} == {f"saucenao:{i}" for i in ids}
    assert all(j.status == JobStatus.pending for j in queued)
    status = client.get("/api/saucenao/status").json()
    assert status["queued"] == 3
    assert status["consented_at"]  # the confirmed dialog counts as consent
    assert sauce.calls == []  # nothing is uploaded until the worker runs

    again = client.post("/api/bulk/saucenao", json={"image_ids": ids, "confirm": True}).json()
    assert again["queued"] == 0
    assert again["skipped"]["queued"] == 3


def test_refresh_also_queues_pictures_searched_before(client, session, sauce):
    image_id = picture(session)
    searched_before(session, image_id)
    plain = client.post("/api/bulk/saucenao", json={"image_ids": [image_id]}).json()
    assert plain["send"] == 0
    again = client.post("/api/bulk/saucenao", json={"image_ids": [image_id], "refresh": True})
    assert again.json()["send"] == 1


def test_a_selection_never_exceeds_the_searches_left_today(client, session, sauce):
    ids = [picture(session, n) for n in (1, 2, 3)]
    now = dt.datetime.now(dt.UTC)
    quota = {"short_limit": 4, "long_limit": 100, "long_remaining": 2, "at": now.isoformat()}
    session.add(SettingKV(key="saucenao_quota", value=json.dumps(quota)))
    session.commit()
    data = client.post("/api/bulk/saucenao", json={"image_ids": ids}).json()
    assert data["send"] == 2
    assert data["skipped"]["over_limit"] == 1
    assert data["searches_left"] == 2

    # an answer from two days ago no longer counts: a full day again
    quota["at"] = (now - dt.timedelta(days=2)).isoformat()
    session.get(SettingKV, "saucenao_quota").value = json.dumps(quota)
    session.commit()
    assert client.post("/api/bulk/saucenao", json={"image_ids": ids}).json()["send"] == 3


def test_a_selection_is_refused_while_switched_off(client, session, sauce, monkeypatch):
    monkeypatch.setattr(settings, "saucenao_enabled", False)
    image_id = picture(session)
    resp = client.post("/api/bulk/saucenao", json={"image_ids": [image_id], "confirm": True})
    assert resp.status_code == 409
    assert resp.json()["kind"] == "disabled"
    assert jobs(session) == []


def test_the_worker_searches_queued_pictures_in_order(client, session, sauce):
    ids = queue_pictures(client, session, 2)
    assert run_saucenao_worker()
    assert run_saucenao_worker()
    assert len(sauce.calls) == 2
    assert [j.status for j in jobs(session)] == [JobStatus.done, JobStatus.done]
    for image_id in ids:
        assert client.get(f"/api/images/{image_id}/saucenao").json()["top_similarity"] == 93.5
    assert client.get("/api/saucenao/status").json()["queued"] == 0


def test_a_used_up_30s_window_holds_the_rest_of_the_queue(client, session, sauce):
    queue_pictures(client, session, 2)
    sauce.reply.json = {**ANSWER, "header": {**ANSWER["header"], "short_remaining": 0}}
    assert run_saucenao_worker()
    first, second = jobs(session)
    assert first.status == JobStatus.done
    cooldown = client.get("/api/saucenao/status").json()["cooldown"]
    assert cooldown["kind"] == "rate_limited"
    assert second.run_after.replace(tzinfo=dt.UTC) > dt.datetime.now(dt.UTC)
    assert not run_saucenao_worker()  # nothing runnable until the window has passed
    assert len(sauce.calls) == 1


def test_a_rate_limit_answer_puts_the_search_back_without_spending_an_attempt(
    client, session, sauce
):
    queue_pictures(client, session, 2)
    sauce.reply.status = 429
    sauce.reply.json = {"header": {"user_id": "4242", "status": 2, "message": "Search Rate"}}
    assert run_saucenao_worker()
    first, second = jobs(session)
    assert first.status == JobStatus.pending
    assert first.attempts == 0
    assert first.error.startswith("waiting:")
    now = dt.datetime.now(dt.UTC)
    assert first.run_after.replace(tzinfo=dt.UTC) > now
    assert second.run_after.replace(tzinfo=dt.UTC) > now
    assert not run_saucenao_worker()
    assert len(sauce.calls) == 1


def test_switching_off_cancels_the_searches_still_queued(client, session, sauce):
    queue_pictures(client, session, 2)
    put = client.put("/api/settings", json={"values": {"saucenao_enabled": False}})
    assert put.json()["jobs"]["saucenao_cancelled"] == 2
    assert [j.status for j in jobs(session)] == [JobStatus.cancelled] * 2
    assert client.get("/api/saucenao/status").json()["queued"] == 0


def test_a_queued_search_never_runs_once_switched_off(client, session, sauce, monkeypatch):
    queue_pictures(client, session, 2)
    monkeypatch.setattr(settings, "saucenao_enabled", False)
    assert run_saucenao_worker()
    assert [j.status for j in jobs(session)] == [JobStatus.cancelled] * 2
    assert sauce.calls == []


def test_a_rejected_key_cancels_the_rest_of_the_queue(client, session, sauce):
    queue_pictures(client, session, 3)
    sauce.reply.status = 403
    sauce.reply.json = {"header": {"user_id": 0, "status": -2, "message": "Invalid API key"}}
    assert run_saucenao_worker()
    assert [j.status for j in jobs(session)] == [JobStatus.cancelled] * 3
    assert "API key" in jobs(session)[0].error
    assert len(sauce.calls) == 1


def test_a_search_saucenao_could_not_answer_is_retried(client, session, sauce):
    queue_pictures(client, session, 1)
    sauce.reply.status = 500
    sauce.reply.text = "oops"
    assert run_saucenao_worker()
    (job,) = jobs(session)
    assert job.status == JobStatus.pending
    assert job.attempts == 1
    assert "HTTP 500" in job.error


def test_the_worker_skips_pictures_searched_meanwhile(client, session, sauce):
    (image_id,) = queue_pictures(client, session, 1)
    searched_before(session, image_id)
    assert run_saucenao_worker()
    assert jobs(session)[0].status == JobStatus.done
    assert sauce.calls == []


def test_cancelling_the_queue_from_the_board(client, session, sauce):
    queue_pictures(client, session, 2)
    assert client.delete("/api/saucenao/queue").json() == {"cancelled": 2}
    assert not run_saucenao_worker()
    assert sauce.calls == []


def test_saucenao_searches_get_a_worker_loop_of_their_own():
    loops = build_workers(None, 2)
    assert [w.name for w in loops] == ["worker-0", "worker-1", "worker-saucenao", "worker-delete"]
    assert loops[2].types == [JobType.saucenao]
    assert all(JobType.saucenao not in w.types for w in loops[:2])
    assert JobType.tag in loops[0].types
    assert [w.types for w in build_workers([JobType.tag], 1)] == [[JobType.tag]]
    assert [w.name for w in build_workers([JobType.saucenao], 2)] == ["worker-saucenao"]


def test_search_finds_pictures_by_their_source_results(client, session, sauce):
    strong = picture(session, 1)
    weak = picture(session, 2)
    never = picture(session, 3)
    searched_before(session, strong, 93.5)
    searched_before(session, weak, 61.0)

    def ids(q: str) -> set[int]:
        resp = client.get("/api/search", params={"q": q})
        assert resp.status_code == 200, resp.text
        return {item["id"] for item in resp.json()["items"]}

    assert ids("source:found") == {strong}
    assert ids("source:none") == {weak}
    assert ids("source:searched") == {strong, weak}
    assert ids("-source:searched") == {never}
    assert client.get("/api/search", params={"q": "source:maybe"}).status_code == 400


# --------------------------------------------------------------------------- tag offers


def offers_for(client, image_id: int) -> list[dict]:
    return client.get(f"/api/images/{image_id}/saucenao").json()["offers"]


def brief(offers: list[dict]) -> list[tuple]:
    return [(o["category"], o["name"], o["on_image"], o["booru"]) for o in offers]


def test_a_strong_booru_match_offers_its_artist_characters_and_series(client, session, sauce):
    image_id = picture(session)
    rem = get_tag(session, "rem (re:zero)", TagCategory.character)  # also makes re:zero
    set_manual_tag(session, image_id, rem)
    get_tag(session, "artist_a", TagCategory.artist)
    session.commit()
    consent(client)

    found = client.post(f"/api/images/{image_id}/saucenao").json()
    # only the 93.5% Danbooru match clears the 80% cut-off; the weaker ones offer nothing
    assert brief(found["offers"]) == [
        ("artist", "artist_a", False, True),
        ("artist", "artist_b", False, True),
        ("character", "rem_(re:zero)", True, True),
        ("series", "re:zero", False, True),
    ]
    artist_a, artist_b, character, series = found["offers"]
    assert artist_a["tag_id"] is not None and artist_b["tag_id"] is None  # artist_b is new
    assert character["tag_id"] == rem.id
    assert series["tag_id"] == rem.series_tag_id
    assert artist_a["from"] == "Danbooru" and artist_a["similarity"] == 93.5
    assert offers_for(client, image_id) == found["offers"]  # the cached result offers the same


def test_other_sites_only_offer_the_author_as_an_artist(client, session, sauce, monkeypatch):
    monkeypatch.setattr(settings, "saucenao_min_similarity", 60.0)
    image_id = picture(session)
    consent(client)
    offers = client.post(f"/api/images/{image_id}/saucenao").json()["offers"]
    assert [(o["name"], o["booru"], o["from"]) for o in offers if not o["booru"]] == [
        ("x", False, "Brand New"),
        ("someone", False, "pixiv"),
    ]


def test_offers_use_the_boards_own_name_for_aliases_and_merged_tags(client, session, sauce):
    image_id = picture(session)
    real_b = get_tag(session, "real_b", TagCategory.artist)
    session.add(TagAlias(tag_id=real_b.id, alias="artist_b"))
    survivor = get_tag(session, "artist_a_new", TagCategory.artist)
    get_tag(session, "artist_a", TagCategory.artist).merged_into_id = survivor.id
    session.commit()
    consent(client)
    offers = client.post(f"/api/images/{image_id}/saucenao").json()["offers"]
    artists = [(o["name"], o["tag_id"]) for o in offers if o["category"] == "artist"]
    assert artists == [("artist_a_new", survivor.id), ("real_b", real_b.id)]


def test_original_is_not_offered_as_a_series(client, session, sauce):
    image_id = picture(session)
    best = {
        **ANSWER["results"][1],
        "data": {**ANSWER["results"][1]["data"], "material": "original"},
    }
    sauce.reply.json = {**ANSWER, "results": [best]}
    consent(client)
    offers = client.post(f"/api/images/{image_id}/saucenao").json()["offers"]
    assert "series" not in {o["category"] for o in offers}


def test_adding_an_offered_tag_marks_it_on_the_picture(client, session, sauce):
    image_id = picture(session)
    consent(client)
    client.post(f"/api/images/{image_id}/saucenao")
    added = client.post(
        f"/api/images/{image_id}/tags", json={"name": "artist_b", "category": "artist"}
    )
    assert added.status_code == 201
    offer = next(o for o in offers_for(client, image_id) if o["name"] == "artist_b")
    assert offer["on_image"] is True
    assert offer["tag_id"] == added.json()["tag_id"]

"""SauceNAO reverse image search: upload one small JPEG, keep the parsed matches.

Opt-in only (``saucenao_enabled``). What leaves the house is the image's grid thumbnail
(``thumb_size``, 256 px by default), never the original. The API key comes from
SAUCENAO_API_KEY; it travels as a query parameter, so httpx's per-request log line is
turned down and error messages never include the request URL.

Limits are per account (free: 4 searches per 30 s, 100 per day) and come back with every
answer. The last ones seen, a cool-down after a limit or a Cloudflare refusal, and the
user's one-time consent live in ``settings_kv``.

A selection is searched by queueing one ``saucenao`` job per picture; the worker runs
them on a loop of their own and a cool-down pushes every queued search back to its end.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .. import __version__
from ..enums import JobStatus, JobType, TagCategory, TagStatus
from ..models import Image, ImageTag, Job, ReverseSearch, SettingKV, Tag, TagAlias, utcnow
from ..search.query import RATING_LEVELS
from ..settings import settings
from . import queue
from .tags import canonical_name

log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO line carries the key

PROVIDER = "saucenao"
ENDPOINT = "https://saucenao.com/search.php"
TIMEOUT_SECONDS = 30
RESULTS_REQUESTED = 8
CONSENT_KEY = "saucenao_consent_at"
QUOTA_KEY = "saucenao_quota"
COOLDOWN_KEY = "saucenao_cooldown"
# Tests swap in an httpx.MockTransport here.
TRANSPORT: httpx.BaseTransport | None = None

# How long to stop searching after each kind of refusal (seconds).
COOLDOWNS = {"rate_limited": 30, "daily_limit": 3600, "blocked": 300}
# Refusals after which queued searches wait for the cool-down instead of failing.
WAIT_KINDS = ("cooling_down", "rate_limited", "daily_limit", "blocked")
# Assumed until the first answer reports the account's own limits.
DEFAULT_SHORT_LIMIT = 4
DEFAULT_DAILY_LIMIT = 100
JOB_PRIORITY = 5
OPEN_STATUSES = (JobStatus.pending, JobStatus.running, JobStatus.paused)

# index_id -> display name (https://saucenao.com/tools/examples/api/index_details.txt).
# The API's own index_name carries the matched file name ("Index #5: Pixiv Images - 1_s.jpg").
INDEX_NAMES = {
    0: "H-Magazines",
    2: "H-Game CG",
    5: "pixiv",
    6: "pixiv (historical)",
    8: "Nico Nico Seiga",
    9: "Danbooru",
    10: "drawr",
    11: "Nijie",
    12: "yande.re",
    16: "FAKKU",
    18: "nhentai",
    19: "2D-Market",
    20: "MediBang",
    21: "Anime",
    22: "H-Anime",
    23: "Movies",
    24: "Shows",
    25: "Gelbooru",
    26: "Konachan",
    27: "Sankaku Channel",
    28: "Anime-Pictures",
    29: "e621",
    30: "Idol Complex",
    31: "bcy illust",
    32: "bcy cosplay",
    33: "PortalGraphics",
    34: "deviantArt",
    35: "Pawoo",
    36: "Madokami",
    37: "MangaDex",
    38: "E-Hentai",
    39: "ArtStation",
    40: "FurAffinity",
    41: "Twitter",
    42: "Furry Network",
    43: "Kemono",
    44: "Skeb",
}
# Indexes whose creator / characters / material are booru tags (Danbooru's vocabulary).
BOORU_INDEXES = frozenset({9, 12, 25, 26, 27, 28, 29, 30})
# Booru "copyright" values that are not a series.
NOT_A_SERIES_MATERIAL = frozenset({"original", "copyright_request", "various"})
AUTHOR_FIELDS = (
    "member_name",
    "author_name",
    "creator",
    "twitter_user_handle",
    "user_name",
    "artist",
    "company",
)


class SauceNaoError(Exception):
    """A search that gave no usable answer; ``kind`` says why, for the API and the UI.

    Kinds: disabled, no_key, consent, not_allowed, cooling_down, bad_key, blocked,
    rate_limited, daily_limit, bad_image, unavailable.
    """

    def __init__(self, kind: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retry_after = retry_after


@dataclass
class Answer:
    results: list[dict[str, Any]]
    quota: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- state


def _get_json(session: Session, key: str) -> dict[str, Any] | None:
    row = session.get(SettingKV, key)
    if row is None:
        return None
    try:
        value = json.loads(row.value)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _set_json(session: Session, key: str, value: dict[str, Any]) -> None:
    row = session.get(SettingKV, key)
    if row is None:
        session.add(SettingKV(key=key, value=json.dumps(value)))
    else:
        row.value = json.dumps(value)


def consented_at(session: Session) -> str | None:
    row = session.get(SettingKV, CONSENT_KEY)
    return row.value if row is not None else None


def record_consent(session: Session) -> str:
    stamp = utcnow().isoformat()
    row = session.get(SettingKV, CONSENT_KEY)
    if row is None:
        session.add(SettingKV(key=CONSENT_KEY, value=stamp))
    else:
        row.value = stamp
    return stamp


def last_quota(session: Session) -> dict[str, Any] | None:
    return _get_json(session, QUOTA_KEY)


def cooldown(session: Session) -> dict[str, Any] | None:
    """The active cool-down ({kind, message, until}), or None once it has passed."""
    value = _get_json(session, COOLDOWN_KEY)
    if not value:
        return None
    try:
        until = dt.datetime.fromisoformat(str(value["until"]))
    except (KeyError, ValueError):
        return None
    return value if until > utcnow() else None


def start_cooldown(session: Session, error: SauceNaoError) -> dt.datetime | None:
    """Stop searching for a while; queued searches move to the end of the pause."""
    seconds = error.retry_after or COOLDOWNS.get(error.kind)
    if not seconds:
        return None
    until = utcnow() + dt.timedelta(seconds=seconds)
    _set_json(
        session,
        COOLDOWN_KEY,
        {"kind": error.kind, "message": error.message, "until": until.isoformat()},
    )
    defer_queued(session, until)
    return until


def defer_queued(session: Session, until: dt.datetime) -> None:
    """Hold every waiting search until ``until`` (they keep their order)."""
    session.execute(
        update(Job)
        .where(
            Job.type == JobType.saucenao,
            Job.status == JobStatus.pending,
            Job.run_after < until,
        )
        .values(run_after=until)
    )


def pace(session: Session, quota: dict[str, int]) -> None:
    """Wait out a limit the last answer says is used up, instead of being refused."""
    if quota.get("long_remaining", 1) <= 0:
        start_cooldown(
            session, SauceNaoError("daily_limit", "Today's SauceNAO searches are used up.")
        )
    elif quota.get("short_remaining", 1) <= 0:
        start_cooldown(
            session, SauceNaoError("rate_limited", "Waiting for SauceNAO's 30-second limit.")
        )


# --------------------------------------------------------------------------- policy


def refusal(image: Image) -> str | None:
    """Why this image must not be uploaded, or None when it may be."""
    if (image.media_kind or "image") == "video":
        return "Videos can't be searched on SauceNAO yet."
    if image.tag_model is None:
        return "This picture hasn't been tagged yet, so its rating is unknown."
    ceiling = settings.saucenao_max_rating
    levels = RATING_LEVELS[: RATING_LEVELS.index(ceiling) + 1] if ceiling in RATING_LEVELS else ()
    if image.rating not in levels:
        return (
            f"This picture is rated {image.rating}; only pictures rated up to {ceiling} are "
            "sent to SauceNAO (Settings → Reverse search)."
        )
    return None


def check_enabled() -> None:
    """Raise unless the feature is switched on and has a key."""
    if not settings.saucenao_enabled:
        raise SauceNaoError(
            "disabled", "SauceNAO search is switched off (Settings → Reverse search)."
        )
    if not settings.saucenao_api_key.strip():
        raise SauceNaoError("no_key", "No SauceNAO API key: set SAUCENAO_API_KEY in .env.")


def check_ready(session: Session) -> None:
    """Raise unless the feature is switched on, has a key, and is not cooling down."""
    check_enabled()
    active = cooldown(session)
    if active:
        left = dt.datetime.fromisoformat(str(active["until"])) - utcnow()
        raise SauceNaoError(
            "cooling_down",
            str(active.get("message") or "SauceNAO asked us to wait."),
            retry_after=max(1, int(left.total_seconds())),
        )


def upload_bytes(image: Image) -> bytes:
    """The grid thumbnail as JPEG bytes, built from the source if it is not cached yet."""
    from ..tasks.handlers import resolve_source
    from . import thumbs

    size = settings.thumb_size
    path = thumbs.thumb_path(image.id, size)
    if not path.is_file():
        thumbs.build_thumbs(resolve_source(image), image.id, (size,))
    return path.read_bytes()


# --------------------------------------------------------------------------- the call


def _http_url(value: Any) -> str | None:
    return value if isinstance(value, str) and value.startswith(("https://", "http://")) else None


def _text(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value if v)
    return str(value).strip() if value not in (None, "") else ""


def index_name(index_id: int, raw: str) -> str:
    if index_id in INDEX_NAMES:
        return INDEX_NAMES[index_id]
    name = re.sub(r"^Index #\d+:\s*", "", raw or "")
    return re.sub(r"\s+-\s+.*$", "", name) or "unknown index"


def _author_url(data: dict[str, Any]) -> str | None:
    if data.get("pixiv_id") and data.get("member_id"):
        return f"https://www.pixiv.net/users/{data['member_id']}"
    if data.get("twitter_user_handle"):
        return f"https://twitter.com/{data['twitter_user_handle']}"
    return _http_url(data.get("author_url"))


def parse_result(raw: dict[str, Any]) -> dict[str, Any]:
    """One SauceNAO match, trimmed to what the board shows. Links are http(s) only."""
    header = raw.get("header") or {}
    data = raw.get("data") or {}
    try:
        index_id = int(header.get("index_id", -1))
    except (TypeError, ValueError):
        index_id = -1
    try:
        similarity = float(header.get("similarity", 0))
    except (TypeError, ValueError):
        similarity = 0.0
    urls = [u for u in (data.get("ext_urls") or []) if _http_url(u)]
    source = _text(data.get("source"))
    if _http_url(source) and source not in urls:
        urls.append(source)
        source = ""
    return {
        "index_id": index_id,
        "index": index_name(index_id, str(header.get("index_name", ""))),
        "similarity": similarity,
        "thumbnail": _http_url(header.get("thumbnail")),
        "hidden": bool(header.get("hidden")),
        "urls": urls[:6],
        "title": _text(data.get("title") or data.get("eng_name") or data.get("jp_name")),
        "author": next((_text(data[k]) for k in AUTHOR_FIELDS if _text(data.get(k))), ""),
        "author_url": _author_url(data),
        "characters": _text(data.get("characters")),
        "material": _text(data.get("material")),
        "source": source,
    }


def _quota(header: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in ("short_limit", "long_limit", "short_remaining", "long_remaining"):
        try:
            out[key] = int(header[key])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def search(jpeg: bytes) -> Answer:
    """Upload ``jpeg`` and return the parsed matches, best first. Raises SauceNaoError."""
    params = {
        "output_type": 2,
        "numres": RESULTS_REQUESTED,
        "db": 999,
        "api_key": settings.saucenao_api_key.strip(),
    }
    try:
        with httpx.Client(
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": f"artwork-board/{__version__}"},
            transport=TRANSPORT,
        ) as client:
            resp = client.post(
                ENDPOINT, params=params, files={"file": ("image.jpg", jpeg, "image/jpeg")}
            )
    except httpx.HTTPError as exc:  # the message would include the URL, and with it the key
        raise SauceNaoError(
            "unavailable", f"SauceNAO did not answer ({type(exc).__name__})."
        ) from None

    if resp.headers.get("cf-mitigated") == "challenge":
        raise SauceNaoError(
            "blocked",
            "SauceNAO's Cloudflare protection is refusing uploads from servers right now. "
            "Try again later.",
        )
    try:
        data = resp.json()
    except ValueError:
        data = None
    header = data.get("header") if isinstance(data, dict) else None
    header = header if isinstance(header, dict) else {}
    message = re.sub(r"<[^>]+>", " ", _text(header.get("message")))
    message = " ".join(message.split())[:300]

    if resp.status_code == 403:
        raise SauceNaoError("bad_key", "SauceNAO rejected the API key (SAUCENAO_API_KEY).")
    if resp.status_code == 429:
        if "daily" in message.lower():
            raise SauceNaoError(
                "daily_limit", "Today's SauceNAO searches are used up. Try again later."
            )
        raise SauceNaoError(
            "rate_limited", "Too many SauceNAO searches in 30 seconds. Try again shortly."
        )
    if resp.status_code != 200 or not header:
        raise SauceNaoError("unavailable", f"SauceNAO answered HTTP {resp.status_code}.")

    try:
        status = int(header.get("status", 0))
        user_id = int(header.get("user_id", 0) or 0)
    except (TypeError, ValueError):
        status, user_id = -1, 0
    if status < 0:
        raise SauceNaoError("bad_image", message or "SauceNAO could not use this picture.")
    if user_id <= 0:
        raise SauceNaoError("unavailable", message or "SauceNAO's API did not answer.")
    if status > 0:  # some indexes failed; what came back is still usable
        log.info("SauceNAO: partial answer (status %d)", status)

    results = [parse_result(r) for r in (data.get("results") or []) if isinstance(r, dict)]
    results.sort(key=lambda r: r["similarity"], reverse=True)
    return Answer(results=results, quota=_quota(header))


def search_image(session: Session, image: Image) -> ReverseSearch:
    """Check the feature and the image, search, and store the answer. Caller commits."""
    check_ready(session)
    if not consented_at(session):
        raise SauceNaoError(
            "consent",
            "Confirm once that pictures may be sent to SauceNAO before searching.",
        )
    reason = refusal(image)
    if reason:
        raise SauceNaoError("not_allowed", reason)
    try:
        answer = search(upload_bytes(image))
    except SauceNaoError as exc:
        start_cooldown(session, exc)
        raise
    if answer.quota:
        _set_json(session, QUOTA_KEY, {**answer.quota, "at": utcnow().isoformat()})
        pace(session, answer.quota)
    row = session.execute(
        select(ReverseSearch).where(
            ReverseSearch.image_id == image.id, ReverseSearch.provider == PROVIDER
        )
    ).scalar_one_or_none()
    if row is None:
        row = ReverseSearch(image_id=image.id, provider=PROVIDER)
        session.add(row)
    row.results = answer.results
    row.top_similarity = answer.results[0]["similarity"] if answer.results else None
    row.searched_at = utcnow()
    session.flush()
    return row


def cached(session: Session, image_id: int) -> ReverseSearch | None:
    return session.execute(
        select(ReverseSearch).where(
            ReverseSearch.image_id == image_id, ReverseSearch.provider == PROVIDER
        )
    ).scalar_one_or_none()


def _names(value: str) -> list[str]:
    return [n for n in (canonical_name(part) for part in re.split(r"[,\n]", value or "")) if n]


def _existing_tag(session: Session, name: str, category: TagCategory) -> Tag | None:
    """The board's tag for this name: exact, else an alias, following merges."""
    tag = session.execute(
        select(Tag).where(Tag.name == name, Tag.category == category)
    ).scalar_one_or_none()
    if tag is None:
        tag = session.execute(
            select(Tag)
            .join(TagAlias, TagAlias.tag_id == Tag.id)
            .where(TagAlias.alias == name, Tag.category == category)
            .limit(1)
        ).scalar_one_or_none()
    seen: set[int] = set()
    while tag is not None and tag.merged_into_id and tag.id not in seen:
        seen.add(tag.id)
        tag = session.get(Tag, tag.merged_into_id)
    return tag


def tag_offers(session: Session, image_id: int, results: list[dict[str, Any]]) -> list[dict]:
    """Tags the strong matches suggest for this image, for the user to add with one click.

    Booru matches name the artist, characters and series in Danbooru's vocabulary, which
    is the board's own (WD14 uses it); other sites only give the author's display name,
    so those offers say so (``booru`` false). Nothing is ever added automatically.
    """
    offers: dict[tuple[str, str], dict[str, Any]] = {}
    for match in results:
        if match.get("similarity", 0) < settings.saucenao_min_similarity:
            continue
        booru = match.get("index_id") in BOORU_INDEXES
        pairs: list[tuple[TagCategory, str]] = []
        if booru:
            pairs += [(TagCategory.artist, n) for n in _names(match.get("author", ""))]
            pairs += [(TagCategory.character, n) for n in _names(match.get("characters", ""))]
            pairs += [
                (TagCategory.series, n)
                for n in _names(match.get("material", ""))
                if n not in NOT_A_SERIES_MATERIAL
            ]
        elif match.get("author"):
            name = canonical_name(str(match["author"]).lstrip("@"))
            if name:
                pairs.append((TagCategory.artist, name))
        for category, name in pairs:
            tag = _existing_tag(session, name, category)
            key = (category.value, tag.name if tag else name)
            if key in offers:
                continue
            offers[key] = {
                "category": category.value,
                "name": key[1],
                "tag_id": tag.id if tag else None,
                "pictures": tag.count.confirmed if tag is not None and tag.count else 0,
                "booru": booru,
                "from": match.get("index"),
                "similarity": match.get("similarity"),
            }
    tag_ids = [o["tag_id"] for o in offers.values() if o["tag_id"] is not None]
    on_image = set(
        session.execute(
            select(ImageTag.tag_id).where(
                ImageTag.image_id == image_id,
                ImageTag.tag_id.in_(tag_ids),
                ImageTag.status == TagStatus.confirmed,
            )
        ).scalars()
    )
    order = {"artist": 0, "character": 1, "series": 2}
    out = sorted(offers.values(), key=lambda o: (order[o["category"]], -(o["similarity"] or 0)))
    for offer in out:
        offer["on_image"] = offer["tag_id"] in on_image
    return out


def result_out(session: Session, row: ReverseSearch | None) -> dict[str, Any]:
    if row is None:
        return {
            "status": "none",
            "results": [],
            "searched_at": None,
            "top_similarity": None,
            "offers": [],
        }
    results = row.results or []
    return {
        "status": "ok",
        "results": results,
        "searched_at": row.searched_at,
        "top_similarity": row.top_similarity,
        "offers": tag_offers(session, row.image_id, results),
    }


# --------------------------------------------------------------------------- selections


def dedupe_key(image_id: int) -> str:
    return f"saucenao:{image_id}"


def queued_ids(session: Session) -> set[int]:
    """Images with a search queued or running."""
    payloads = session.execute(
        select(Job.payload).where(Job.type == JobType.saucenao, Job.status.in_(OPEN_STATUSES))
    ).scalars()
    return {int(p.get("image_id", 0)) for p in payloads if isinstance(p, dict)}


def searches_left(session: Session) -> int | None:
    """Today's searches left by the last answer (a day-old answer means a full day again)."""
    quota = last_quota(session)
    if not quota:
        return None
    try:
        at = dt.datetime.fromisoformat(str(quota.get("at")))
    except ValueError:
        at = None
    if at is not None and utcnow() - at < dt.timedelta(days=1) and "long_remaining" in quota:
        return max(0, int(quota["long_remaining"]))
    return int(quota.get("long_limit", DEFAULT_DAILY_LIMIT))


def plan_selection(
    session: Session, image_ids: Iterable[int], *, refresh: bool = False
) -> dict[str, Any]:
    """Which of these images a bulk search would send, and why the others are skipped.

    Never more than today's searches left (a free day's worth before the first answer),
    minus searches already queued.
    """
    ids = list(dict.fromkeys(int(i) for i in image_ids))
    images = {
        img.id: img for img in session.execute(select(Image).where(Image.id.in_(ids))).scalars()
    }
    searched = set(
        session.execute(
            select(ReverseSearch.image_id).where(
                ReverseSearch.image_id.in_(ids), ReverseSearch.provider == PROVIDER
            )
        ).scalars()
    )
    waiting = queued_ids(session)
    left = searches_left(session)
    room = max(0, (DEFAULT_DAILY_LIMIT if left is None else left) - len(waiting))
    send: list[int] = []
    skipped = {"not_allowed": 0, "searched": 0, "queued": 0, "over_limit": 0, "missing": 0}
    for image_id in ids:
        image = images.get(image_id)
        if image is None:
            skipped["missing"] += 1
        elif refusal(image):
            skipped["not_allowed"] += 1
        elif image_id in waiting:
            skipped["queued"] += 1
        elif image_id in searched and not refresh:
            skipped["searched"] += 1
        elif len(send) >= room:
            skipped["over_limit"] += 1
        else:
            send.append(image_id)
    return {
        "send": send,
        "skipped": skipped,
        "already_searched": len(searched),
        "searches_left": left,
        "queued_before": len(waiting),
        "estimate_seconds": estimate_seconds(session, len(waiting) + len(send)),
    }


def estimate_seconds(session: Session, searches: int) -> int:
    """Rough time for this many searches at the 30-second limit, after any cool-down."""
    if searches <= 0:
        return 0
    quota = last_quota(session) or {}
    per_window = max(1, int(quota.get("short_limit", DEFAULT_SHORT_LIMIT)))
    seconds = math.ceil(searches / per_window) * 30
    active = cooldown(session)
    if active:
        left = dt.datetime.fromisoformat(str(active["until"])) - utcnow()
        seconds += max(0, int(left.total_seconds()))
    return seconds


def queue_selection(session: Session, image_ids: list[int], *, refresh: bool = False) -> int:
    """One job per image, run in order by the worker's SauceNAO loop. Caller commits."""
    active = cooldown(session)
    start = dt.datetime.fromisoformat(str(active["until"])) if active else None
    queued = 0
    for image_id in image_ids:
        job = queue.enqueue(
            session,
            JobType.saucenao,
            {"image_id": image_id, "refresh": refresh},
            priority=JOB_PRIORITY,
            run_after=start,
            dedupe_key=dedupe_key(image_id),
            max_attempts=3,
        )
        queued += job is not None
    return queued


def cancel_queued(session: Session, reason: str = "cancelled") -> int:
    """Drop every search still waiting in the queue. Caller commits."""
    return session.execute(
        update(Job)
        .where(
            Job.type == JobType.saucenao,
            Job.status.in_([JobStatus.pending, JobStatus.paused]),
        )
        .values(status=JobStatus.cancelled, error=reason, finished_at=utcnow())
    ).rowcount


__all__ = [
    "Answer",
    "SauceNaoError",
    "WAIT_KINDS",
    "cached",
    "cancel_queued",
    "check_enabled",
    "check_ready",
    "consented_at",
    "cooldown",
    "last_quota",
    "parse_result",
    "plan_selection",
    "queue_selection",
    "queued_ids",
    "record_consent",
    "refusal",
    "result_out",
    "tag_offers",
    "search",
    "search_image",
]

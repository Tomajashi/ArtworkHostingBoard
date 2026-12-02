"""Image series: ordered groups of linked pictures (comic pages, multi-page posts, sets).

The detector looks inside one folder at a time and links pictures that share

* a filename stem plus a page number: Pixiv ``12345_p0``, gallery-dl Twitter ``<id>_1``,
  ``name 01`` / ``name_02`` / ``page3``; or
* a post id plus a page number in a gallery-dl style ``.json`` sidecar (``num``/``page``).

Pages are ordered by number, then file mtime, then name. It stays conservative: two or
more pictures, never across folders, never on camera/download names (``IMG_0001``,
``image (2)``), dates or versions (``_v2``). Near-duplicate groups (``dup_group``) are
versions of one picture, not pages, and are left alone.

A picture is a member of at most one series. Pictures a human took out stay as
``removed`` rows so detection never adds them back, like rejected tags; a series a
human reordered keeps that order and only gets new pages appended.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..enums import PathFlag, SeriesKind, SeriesMemberStatus
from ..models import Image, ImagePath, Series, SeriesImage, SettingKV
from .artist_rules import FolderListings, read_sidecar, sidecar_path

log = logging.getLogger(__name__)

WATERMARK_KEY = "series_last_path_id"
MAX_PAGE = 999
MAX_TITLE = 256

MEMBER = SeriesMemberStatus.member
REMOVED = SeriesMemberStatus.removed

# ``12345678_p0``, ``12345678_p3_master1200`` (also inside a longer name)
PIXIV_PAGE = re.compile(
    r"^(?P<stem>.*?\d{5,12})_p(?P<num>\d{1,4})(?:_(?:master|square|custom)\d+)?$", re.I
)
TRAILING_NUMBER = re.compile(r"^(?P<stem>.*?)(?P<num>\d{1,4})$")
SEPARATORS = re.compile(r"[\s_\-.#]+$")
PAGE_MARKER = re.compile(r"(?:^|(?<=[^a-z]))(?:p|pg|page|pages|part|pt|no|nr)\.?$", re.I)
# a number after these names a version or an alternative, not a page
VERSION_MARKER = re.compile(
    r"(?:^|(?<=[^a-z]))(?:v|ver|version|alt|edit|edited|rev|var|variant|take|draft)$", re.I
)
DATE_TAIL = re.compile(r"\d{2,4}[-_.:]\d{1,2}[-_.: ]$")  # 2024-05-01, 12-30-45
COPY_MARKER = re.compile(r"\(\s*\d+\s*\)$")  # "name (1)": a second download, not page 1
GENERIC_STEMS = frozenset(
    {
        "img",
        "image",
        "images",
        "dsc",
        "dscn",
        "dscf",
        "pic",
        "picture",
        "photo",
        "screenshot",
        "screen shot",
        "screenshot from",
        "unknown",
        "untitled",
        "download",
        "file",
        "capture",
        "snapshot",
        "clipboard",
        "new",
        "copy",
        "temp",
        "tmp",
    }
)
LONG_ID = re.compile(r"\d{5,}")

# gallery-dl metadata (``--write-metadata``): the post a file came from and its page in it
SIDECAR_POST_KEYS = ("tweet_id", "post_id", "id")
SIDECAR_PAGE_KEYS = ("num", "page", "page_number")
SIDECAR_COUNT_KEYS = ("count", "page_count")
SIDECAR_TITLE_KEYS = ("title",)


@dataclass
class Picture:
    image_id: int
    path: str
    mtime: float

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass
class NamePage:
    key: str  # normalised stem, "" for bare numbers
    label: str  # the stem as written, for titles
    page: int
    digits: str  # the number as written ("01"), for the bare-number padding check
    strong: bool  # the stem carries a post id (5+ digits)


@dataclass
class SidecarPage:
    key: str
    page: int
    title: str | None = None


@dataclass
class Proposal:
    key: str  # what the pictures were grouped on (hashed into Series.detect_key)
    title: str
    members: list[int] = field(default_factory=list)  # image ids in page order


@dataclass
class DetectResult:
    folders: int = 0
    proposals: int = 0
    created: int = 0
    updated: int = 0
    pictures: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "folders": self.folders,
            "proposals": self.proposals,
            "created": self.created,
            "updated": self.updated,
            "pictures": self.pictures,
        }


# --------------------------------------------------------------------------- signals


def natural_key(name: str) -> tuple[Any, ...]:
    """``page 2`` before ``page 10``."""
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name.lower()))


def _strip_tail(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub("", text)


def name_page(filename: str) -> NamePage | None:
    """The page number a filename carries, with the stem it belongs to (or None)."""
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    stem = stem.strip()
    if not stem or COPY_MARKER.search(stem):
        return None
    pixiv = PIXIV_PAGE.match(stem)
    if pixiv:
        label = pixiv.group("stem")
        return NamePage(
            key=f"pixiv {label.lower()}",
            label=label,
            page=int(pixiv.group("num")),
            digits=pixiv.group("num"),
            strong=True,
        )
    match = TRAILING_NUMBER.match(stem)
    if match is None:
        return None
    raw, digits = match.group("stem"), match.group("num")
    page = int(digits)
    if page > MAX_PAGE or (raw and raw[-1].isdigit()) or DATE_TAIL.search(raw):
        return None  # part of a longer number, a timestamp or a date
    if VERSION_MARKER.search(raw):
        return None
    label = _strip_tail(raw, SEPARATORS)
    if PAGE_MARKER.search(label):
        # "page12" keeps "page" as its stem; "name p12" becomes "name"
        label = _strip_tail(_strip_tail(label, PAGE_MARKER), SEPARATORS) or label
    if VERSION_MARKER.search(label):
        return None
    key = " ".join(re.split(r"[\s_\-.]+", label.lower())).strip()
    if key in GENERIC_STEMS:
        return None
    return NamePage(
        key=key, label=label, page=page, digits=digits, strong=bool(LONG_ID.search(label))
    )


def _sidecar_value(data: dict[str, Any], keys: Sequence[str]) -> Any:
    lowered = {str(k).lower(): v for k, v in data.items()}
    for key in keys:
        value = lowered.get(key)
        if value is not None and value != "":
            return value
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def sidecar_page(data: dict[str, Any]) -> SidecarPage | None:
    """Post id + page from gallery-dl metadata; None for single-picture posts."""
    post = _sidecar_value(data, SIDECAR_POST_KEYS)
    page = _as_int(_sidecar_value(data, SIDECAR_PAGE_KEYS))
    if post is None or isinstance(post, dict | list) or page is None or page > MAX_PAGE:
        return None
    count = _as_int(_sidecar_value(data, SIDECAR_COUNT_KEYS))
    if count is not None and count < 2:
        return None
    category = str(_sidecar_value(data, ("category",)) or "").lower()
    title = _sidecar_value(data, SIDECAR_TITLE_KEYS)
    title = " ".join(str(title).split())[:MAX_TITLE] if isinstance(title, str) else None
    return SidecarPage(key=f"{category}:{post}", page=page, title=title or None)


def _valid_name_group(pages: list[NamePage]) -> bool:
    """Conservative checks on pictures that share a filename stem."""
    distinct = {p.page for p in pages}
    if len(distinct) < 2:
        return False
    if any(p.strong for p in pages):
        return True  # a post id in the name: the numbers are its pages
    if pages[0].key == "":
        # bare numbers ("01.png", "02.png"): only deliberate, zero-padded numbering
        widths = {len(p.digits) for p in pages}
        if len(widths) != 1 or widths.pop() < 2 or not any(p.digits[0] == "0" for p in pages):
            return False
    span = max(distinct) - min(distinct) + 1
    return span <= 2 * len(distinct) + 1  # mostly consecutive, a few pages missing at most


class _Links:
    """Union-find over the pictures of one folder."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, items: Iterable[int]) -> None:
        items = list(items)
        for other in items[1:]:
            a, b = self.find(items[0]), self.find(other)
            if a != b:
                self.parent[b] = a


def propose(
    folder: str,
    pictures: list[Picture],
    sidecars: dict[int, dict[str, Any]] | None = None,
) -> list[Proposal]:
    """Series proposals for one folder's pictures. ``sidecars``: image id -> sidecar JSON."""
    seen: set[int] = set()
    unique: list[Picture] = []
    # two copies of one image in a folder: keep the one whose name has a page number
    for picture in sorted(pictures, key=lambda p: (name_page(p.name) is None, natural_key(p.name))):
        if picture.image_id not in seen:
            seen.add(picture.image_id)
            unique.append(picture)
    pictures = sorted(unique, key=lambda p: natural_key(p.name))
    links = _Links(len(pictures))
    keys: dict[int, list[str]] = {}
    pages: dict[int, int] = {}
    titles: dict[int, str] = {}

    by_name: dict[str, list[tuple[int, NamePage]]] = {}
    for i, picture in enumerate(pictures):
        parsed = name_page(picture.name)
        if parsed is not None:
            by_name.setdefault(parsed.key, []).append((i, parsed))
    for key, group in by_name.items():
        if not _valid_name_group([p for _, p in group]):
            continue
        links.join(i for i, _ in group)
        for i, parsed in group:
            keys.setdefault(i, []).append(f"name:{key}")
            pages[i] = parsed.page
            if parsed.label and not parsed.label.isdigit():
                titles.setdefault(i, parsed.label)
            elif parsed.label:
                titles.setdefault(i, f"{folder.rsplit('/', 1)[-1]} {parsed.label}")

    by_post: dict[str, list[tuple[int, SidecarPage]]] = {}
    for i, picture in enumerate(pictures):
        data = (sidecars or {}).get(picture.image_id)
        parsed_sidecar = sidecar_page(data) if data is not None else None
        if parsed_sidecar is not None:
            by_post.setdefault(parsed_sidecar.key, []).append((i, parsed_sidecar))
    for key, group in by_post.items():
        if len({p.page for _, p in group}) < 2:
            continue
        links.join(i for i, _ in group)
        for i, parsed_sidecar in group:
            keys.setdefault(i, []).append(f"post:{key}")
            pages[i] = parsed_sidecar.page
            if parsed_sidecar.title:
                titles[i] = parsed_sidecar.title

    components: dict[int, list[int]] = {}
    for i in keys:
        components.setdefault(links.find(i), []).append(i)
    proposals: list[Proposal] = []
    for members in components.values():
        if len(members) < 2:
            continue
        members.sort(
            key=lambda i: (
                pages.get(i, MAX_PAGE + 1),
                pictures[i].mtime,
                natural_key(pictures[i].name),
            )
        )
        key = min(k for i in members for k in keys[i])
        title = next((titles[i] for i in members if i in titles), folder.rsplit("/", 1)[-1])
        proposals.append(
            Proposal(
                key=f"{folder}\n{key}",
                title=title[:MAX_TITLE],
                members=[pictures[i].image_id for i in members],
            )
        )
    proposals.sort(key=lambda p: p.members[0])
    return proposals


# --------------------------------------------------------------------------- reading folders


def folder_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _like_prefix(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def folder_pictures(session: Session, folder: str) -> list[Picture]:
    """The live pictures directly inside ``folder`` (not in its subfolders)."""
    prefix = _like_prefix(folder + "/")
    rows = session.execute(
        select(ImagePath.image_id, ImagePath.path, ImagePath.mtime)
        .join(Image, Image.id == ImagePath.image_id)
        .where(
            ImagePath.path.like(prefix + "%", escape="\\"),
            ~ImagePath.path.like(prefix + "%/%", escape="\\"),
            ImagePath.flag == PathFlag.ok,
            Image.trashed_at.is_(None),
            Image.media_kind == "image",
        )
    ).all()
    return [Picture(int(i), str(p), float(m or 0.0)) for i, p, m in rows]


def dirty_folders(session: Session, after_path_id: int) -> list[str]:
    """Folders that gained a file (new picture, copy or move) since ``after_path_id``."""
    stmt = select(ImagePath.path).where(ImagePath.id > after_path_id)
    folders = {folder_of(p) for p in session.scalars(stmt.execution_options(yield_per=5000))}
    return sorted(folders)


def read_sidecars(
    pictures: list[Picture], skip: set[int], listings: FolderListings
) -> dict[int, dict[str, Any]]:
    """image id -> sidecar JSON, for pictures not in ``skip`` (one folder listing, no stats)."""
    out: dict[int, dict[str, Any]] = {}
    for picture in pictures:
        if picture.image_id in skip or picture.image_id in out:
            continue
        found = sidecar_path(picture.path, listings)
        data = read_sidecar(Path(found)) if found is not None else None
        if data is not None:
            out[picture.image_id] = data
    return out


# --------------------------------------------------------------------------- applying


def detect_key(raw: str) -> str:
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _rows(session: Session, series_id: int) -> list[SeriesImage]:
    return list(
        session.execute(
            select(SeriesImage)
            .where(SeriesImage.series_id == series_id)
            .order_by(SeriesImage.position, SeriesImage.id)
        ).scalars()
    )


def _members_elsewhere(
    session: Session, image_ids: Iterable[int], series_id: int | None
) -> set[int]:
    ids = list(image_ids)
    if not ids:
        return set()
    stmt = select(SeriesImage.image_id).where(
        SeriesImage.image_id.in_(ids), SeriesImage.status == MEMBER
    )
    if series_id is not None:
        stmt = stmt.where(SeriesImage.series_id != series_id)
    return {int(i) for i in session.execute(stmt).scalars()}


def _write_order(
    session: Session, series: Series, order: list[int], rows: list[SeriesImage]
) -> None:
    by_image = {r.image_id: r for r in rows}
    for position, image_id in enumerate(order):
        row = by_image.get(image_id)
        if row is None:
            session.add(
                SeriesImage(
                    series_id=series.id, image_id=image_id, position=position, status=MEMBER
                )
            )
        else:
            row.position = position
            row.status = MEMBER
    session.flush()


def apply_proposal(session: Session, proposal: Proposal) -> str:
    """Create or extend the series for one proposal: created | updated | unchanged | skipped."""
    key = detect_key(proposal.key)
    series = session.execute(select(Series).where(Series.detect_key == key)).scalar_one_or_none()
    rows = _rows(session, series.id) if series is not None else []
    removed = {r.image_id for r in rows if r.status == REMOVED}
    current = [r.image_id for r in rows if r.status == MEMBER]
    elsewhere = _members_elsewhere(session, proposal.members, series.id if series else None)
    wanted = [i for i in proposal.members if i not in removed and i not in elsewhere]
    if series is None:
        if len(wanted) < 2:
            return "skipped"
        series = Series(title=proposal.title, kind=SeriesKind.auto, detect_key=key)
        session.add(series)
        session.flush()
        _write_order(session, series, wanted, [])
        return "created"
    have = set(current)
    new = [i for i in wanted if i not in have]
    if series.custom_order:
        order = current + new
    else:
        detected = set(wanted)
        order = wanted + [i for i in current if i not in detected]  # hand-added pages stay
    if order == current or len(order) < 2:
        return "unchanged"
    _write_order(session, series, order, rows)
    return "updated"


def _watermark(session: Session) -> int:
    row = session.get(SettingKV, WATERMARK_KEY)
    try:
        return int(row.value) if row is not None else 0
    except ValueError:
        return 0


def _set_watermark(session: Session, value: int) -> None:
    row = session.get(SettingKV, WATERMARK_KEY)
    if row is None:
        session.add(SettingKV(key=WATERMARK_KEY, value=str(value)))
    else:
        row.value = str(value)


def detect_series(
    session: Session,
    *,
    everything: bool = False,
    job=None,
    commit_every: int = 50,
) -> dict[str, int]:
    """Propose series in every folder that gained files since the last run (or all)."""
    from . import queue

    newest = int(session.execute(select(func.max(ImagePath.id))).scalar() or 0)
    folders = dirty_folders(session, 0 if everything else _watermark(session))
    result = DetectResult()
    listings = FolderListings()
    for index, folder in enumerate(folders, start=1):
        pictures = folder_pictures(session, folder)
        result.folders += 1
        if len(pictures) >= 2:
            named = propose(folder, pictures)
            grouped = {i for p in named for i in p.members}
            sidecars = read_sidecars(pictures, grouped, listings)
            proposals = propose(folder, pictures, sidecars) if sidecars else named
            for proposal in proposals:
                result.proposals += 1
                outcome = apply_proposal(session, proposal)
                if outcome == "created":
                    result.created += 1
                elif outcome == "updated":
                    result.updated += 1
                if outcome in ("created", "updated"):
                    result.pictures += len(proposal.members)
        if index % commit_every == 0:
            session.commit()
            if job is not None:
                queue.set_progress(session, job, index, len(folders))
                session.commit()
    _set_watermark(session, newest)
    session.commit()
    return result.as_dict()


# --------------------------------------------------------------------------- manual edits


class SeriesError(ValueError):
    """A request that does not fit the series (unknown pictures, wrong order...)."""


def visible_members(session: Session, series_id: int) -> list[tuple[SeriesImage, Image]]:
    """Members in order, without pictures that went to the trash."""
    return list(
        session.execute(
            select(SeriesImage, Image)
            .join(Image, Image.id == SeriesImage.image_id)
            .where(
                SeriesImage.series_id == series_id,
                SeriesImage.status == MEMBER,
                Image.trashed_at.is_(None),
            )
            .order_by(SeriesImage.position, SeriesImage.id)
            .options(selectinload(Image.paths))
        ).all()
    )


def visible_ids(session: Session, series_id: int) -> list[int]:
    return [
        int(i)
        for i in session.execute(
            select(SeriesImage.image_id)
            .join(Image, Image.id == SeriesImage.image_id)
            .where(
                SeriesImage.series_id == series_id,
                SeriesImage.status == MEMBER,
                Image.trashed_at.is_(None),
            )
            .order_by(SeriesImage.position, SeriesImage.id)
        ).scalars()
    ]


def membership(session: Session, image_id: int) -> dict[str, Any] | None:
    """Which series a picture is in, its 1-based position and the series size."""
    found = session.execute(
        select(SeriesImage.series_id).where(
            SeriesImage.image_id == image_id, SeriesImage.status == MEMBER
        )
    ).scalar_one_or_none()
    if found is None:
        return None
    series = session.get(Series, found)
    members = visible_ids(session, found)
    if series is None or len(members) < 2 or image_id not in members:
        return None
    return {
        "id": series.id,
        "title": series.title,
        "position": members.index(image_id) + 1,
        "size": len(members),
    }


def _ranked_members():
    """Visible members with their 1-based reading position and their series' size."""
    return (
        select(
            SeriesImage.series_id.label("series_id"),
            SeriesImage.image_id.label("image_id"),
            func.row_number()
            .over(
                partition_by=SeriesImage.series_id,
                order_by=(SeriesImage.position, SeriesImage.id),
            )
            .label("position"),
            func.count().over(partition_by=SeriesImage.series_id).label("size"),
        )
        .join(Image, Image.id == SeriesImage.image_id)
        .where(SeriesImage.status == MEMBER, Image.trashed_at.is_(None))
    )


def pages_of(session: Session, image_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
    """``membership`` for a whole grid page in two queries: image id -> series reference."""
    ids = list(dict.fromkeys(int(i) for i in image_ids))
    if not ids:
        return {}
    wanted = select(SeriesImage.series_id).where(
        SeriesImage.image_id.in_(ids), SeriesImage.status == MEMBER
    )
    ranked = _ranked_members().where(SeriesImage.series_id.in_(wanted)).subquery()
    rows = session.execute(
        select(
            ranked.c.image_id, ranked.c.series_id, ranked.c.position, ranked.c.size, Series.title
        )
        .join(Series, Series.id == ranked.c.series_id)
        .where(ranked.c.image_id.in_(ids), ranked.c.size >= 2)
    ).all()
    return {
        int(image_id): {
            "id": int(series_id),
            "title": title,
            "position": int(position),
            "size": int(size),
        }
        for image_id, series_id, position, size, title in rows
    }


def _sized(min_pages: int = 2):
    """series id -> number of visible pages, for series with at least ``min_pages``."""
    return (
        select(
            SeriesImage.series_id.label("series_id"),
            func.count().label("size"),
        )
        .join(Image, Image.id == SeriesImage.image_id)
        .where(SeriesImage.status == MEMBER, Image.trashed_at.is_(None))
        .group_by(SeriesImage.series_id)
        .having(func.count() >= min_pages)
        .subquery()
    )


def series_ids(session: Session, *, q: str = "") -> list[int]:
    """Every series the list shows for ``q`` (the Series tab's "select all")."""
    sizes = _sized()
    stmt = select(Series.id).join(sizes, sizes.c.series_id == Series.id)
    if q.strip():
        from ..api.deps import like_escape

        needle = f"%{like_escape(q.strip().lower())}%"
        stmt = stmt.where(func.lower(Series.title).like(needle, escape="\\"))
    return [int(i) for i in session.execute(stmt.order_by(Series.id)).scalars()]


def member_ids(session: Session, series_ids: Sequence[int]) -> list[int]:
    """The visible pictures of these series, series by series in reading order."""
    ids = list(dict.fromkeys(int(i) for i in series_ids))
    if not ids:
        return []
    ranked = _ranked_members().where(SeriesImage.series_id.in_(ids)).subquery()
    rows = session.execute(
        select(ranked.c.image_id).order_by(ranked.c.series_id, ranked.c.position)
    ).scalars()
    return list(dict.fromkeys(int(i) for i in rows))


def list_series(
    session: Session, *, q: str = "", sort: str = "pages", limit: int = 60, offset: int = 0
) -> tuple[int, list[tuple[Series, int, Image | None]]]:
    """Series with at least two visible pages: (total, [(series, size, cover picture)])."""
    sizes = _sized()
    stmt = select(Series, sizes.c.size).join(sizes, sizes.c.series_id == Series.id)
    if q.strip():
        from ..api.deps import like_escape

        needle = f"%{like_escape(q.strip().lower())}%"
        stmt = stmt.where(func.lower(Series.title).like(needle, escape="\\"))
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    order = {
        "pages": (sizes.c.size.desc(), Series.id.desc()),
        "newest": (Series.created_at.desc(), Series.id.desc()),
        "title": (func.lower(Series.title), Series.id),
    }.get(sort, (sizes.c.size.desc(), Series.id.desc()))
    rows = session.execute(stmt.order_by(*order).limit(limit).offset(offset)).all()
    ids = [row[0].id for row in rows]
    covers: dict[int, Image] = {}
    if ids:
        ranked = _ranked_members().where(SeriesImage.series_id.in_(ids)).subquery()
        first = (
            select(ranked.c.series_id, ranked.c.image_id).where(ranked.c.position == 1).subquery()
        )
        for series_id, image in session.execute(
            select(first.c.series_id, Image)
            .join(Image, Image.id == first.c.image_id)
            .options(selectinload(Image.paths))
        ).all():
            covers[int(series_id)] = image
    return int(total), [(row[0], int(row[1]), covers.get(row[0].id)) for row in rows]


def _existing_images(session: Session, image_ids: Sequence[int]) -> list[int]:
    have = set(session.execute(select(Image.id).where(Image.id.in_(list(image_ids)))).scalars())
    return [i for i in dict.fromkeys(image_ids) if i in have]


def _take_from_other_series(
    session: Session, image_ids: Sequence[int], series_id: int | None
) -> None:
    """Moving pictures by hand: their old series remembers them as removed."""
    stmt = select(SeriesImage).where(
        SeriesImage.image_id.in_(list(image_ids)), SeriesImage.status == MEMBER
    )
    if series_id is not None:
        stmt = stmt.where(SeriesImage.series_id != series_id)
    touched: set[int] = set()
    for row in session.execute(stmt).scalars():
        row.status = REMOVED
        touched.add(row.series_id)
    session.flush()
    for other in touched:
        _renumber(session, other)


def _renumber(session: Session, series_id: int) -> None:
    for position, row in enumerate(r for r in _rows(session, series_id) if r.status == MEMBER):
        row.position = position
    session.flush()


def auto_order(session: Session, image_ids: Sequence[int]) -> list[int]:
    """The detector's ordering for hand-picked pictures: page number, then mtime, then name."""
    images = session.execute(
        select(Image).where(Image.id.in_(list(image_ids))).options(selectinload(Image.paths))
    ).scalars()

    def sort_key(image: Image) -> tuple[Any, ...]:
        name = image.best_path.rsplit("/", 1)[-1]
        parsed = name_page(name)
        page = parsed.page if parsed else MAX_PAGE + 1
        return (page, image.file_mtime or 0.0, natural_key(name), image.id)

    return [image.id for image in sorted(images, key=sort_key)]


def create_series(session: Session, image_ids: Sequence[int], title: str | None = None) -> Series:
    ids = _existing_images(session, image_ids)
    if len(ids) < 2:
        raise SeriesError("a series needs at least two pictures")
    order = auto_order(session, ids)
    if not title:
        first = session.get(Image, order[0])
        name = first.best_path.rsplit("/", 1)[-1] if first is not None else ""
        parsed = name_page(name)
        title = (parsed.label if parsed and parsed.label else name.rsplit(".", 1)[0]) or "Series"
    _take_from_other_series(session, order, None)
    series = Series(title=title.strip()[:MAX_TITLE], kind=SeriesKind.manual)
    session.add(series)
    session.flush()
    _write_order(session, series, order, [])
    return series


def add_images(session: Session, series: Series, image_ids: Sequence[int]) -> int:
    """Append pictures (also puts removed ones back). Returns how many joined."""
    ids = _existing_images(session, image_ids)
    rows = _rows(session, series.id)
    current = [r.image_id for r in rows if r.status == MEMBER]
    new = [i for i in ids if i not in set(current)]
    if not new:
        return 0
    _take_from_other_series(session, new, series.id)
    _write_order(session, series, current + new, rows)
    return len(new)


def remove_images(session: Session, series: Series, image_ids: Sequence[int]) -> int:
    """Take pictures out and remember it, so detection never puts them back."""
    wanted = set(image_ids)
    removed = 0
    for row in _rows(session, series.id):
        if row.image_id in wanted and row.status == MEMBER:
            row.status = REMOVED
            removed += 1
    session.flush()
    _renumber(session, series.id)
    return removed


def reorder(session: Session, series: Series, image_ids: Sequence[int]) -> None:
    """Set the order of the visible pages; trashed members keep their place at the end."""
    rows = _rows(session, series.id)
    visible = visible_ids(session, series.id)
    order = list(dict.fromkeys(image_ids))
    if sorted(order) != sorted(visible):
        raise SeriesError("the new order must list every picture of the series exactly once")
    hidden = [r.image_id for r in rows if r.status == MEMBER and r.image_id not in set(visible)]
    _write_order(session, series, order + hidden, rows)
    series.custom_order = True
    session.flush()


def dissolve(session: Session, series: Series) -> None:
    """Not a series after all. A detected one is kept, empty, so it is not proposed again."""
    if series.kind == SeriesKind.manual:
        session.delete(series)
    else:
        for row in _rows(session, series.id):
            row.status = REMOVED
    session.flush()


def transfer_membership(session: Session, source_id: int, target_id: int) -> bool:
    """A duplicate copy is being deleted: the kept version takes its place in the series."""
    row = session.execute(
        select(SeriesImage).where(SeriesImage.image_id == source_id, SeriesImage.status == MEMBER)
    ).scalar_one_or_none()
    if row is None or _members_elsewhere(session, [target_id], None):
        return False
    taken = session.execute(
        select(SeriesImage).where(
            SeriesImage.series_id == row.series_id, SeriesImage.image_id == target_id
        )
    ).scalar_one_or_none()
    if taken is not None:  # removed from this series earlier: respect that
        return False
    position = row.position
    row.status = REMOVED
    session.flush()
    session.add(
        SeriesImage(series_id=row.series_id, image_id=target_id, position=position, status=MEMBER)
    )
    session.flush()
    return True

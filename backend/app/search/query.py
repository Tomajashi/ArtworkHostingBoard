"""Booru-style query language: tokenizer, parser, and SQLAlchemy compiler.

Supported (spec §7)::

    rem blue_hair -solo
    character:rem artist:wamp series:re_zero
    (smile or laughing) -rating:explicit
    characters:>=2  rating:general  folder:pixiv/2024  date:>2024-01-01  size:>1920x1080
    sort:newest|oldest|random|random_seed|added|size

Aliases and implications are honoured: a term that resolves to a series tag matches every
image carrying any character of that series.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import BigInteger, Select, and_, cast, func, or_, select
from sqlalchemy.orm import Session

from app.enums import DetectionStatus, PathFlag, TagCategory
from app.models import (
    Detection,
    Image,
    ImagePath,
    ImageTag,
    Tag,
    TagAlias,
    TagCount,
    TagImplication,
)
from app.settings import settings

MAX_CLAUSES = 64

# WD14's four rating heads, ordered by how permissive a viewing context they allow.
RATING_LEVELS = ("general", "sensitive", "questionable", "explicit")

FIELDS = {
    "tag",
    "general",
    "character",
    "characters",
    "series",
    "artist",
    "rating",
    "folder",
    "path",
    "name",
    "date",
    "added",
    "size",
    "width",
    "height",
    "pixels",
    "id",
    "fav",
    "missing",
    "sort",
    "seed",
}

_COMPARATORS = (">=", "<=", ">", "<", "=")
_SIZE_RE = re.compile(r"^(\d+)\s*[xX*]\s*(\d+)$")
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


class QueryError(ValueError):
    """Raised for malformed queries; surfaced to the UI as a 400 with the token offset."""


@dataclass
class Term:
    raw: str
    field: str | None
    value: str
    negated: bool
    op: str | None = None


@dataclass
class OrGroup:
    terms: list[Term]
    negated: bool = False


@dataclass
class ParsedQuery:
    terms: list[Term | OrGroup] = field(default_factory=list)
    sort: str | None = None
    seed: int | None = None
    warnings: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.terms


def tokenize(text: str) -> list[str]:
    """Split on whitespace, keeping parentheses as their own tokens.

    ``-(a or b)`` therefore yields ``-``, ``(``, ``a`` ... and a leading ``-`` token negates
    whatever clause comes next.
    """
    return _TOKEN_RE.findall(text or "")


def _split_field(token: str) -> tuple[str | None, str]:
    if ":" not in token:
        return None, token
    field_name, _, value = token.partition(":")
    return field_name.lower(), value


def _split_op(value: str) -> tuple[str | None, str]:
    for op in _COMPARATORS:
        if value.startswith(op):
            return op, value[len(op) :]
    return None, value


def parse_query(text: str) -> ParsedQuery:
    """Parse a query string. Balanced parens required; ``or`` joins terms inside a group."""
    tokens = tokenize(text)
    parsed = ParsedQuery()
    stack: list[list] = [[]]
    # A '-' before '(' negates the whole group, so remember it per frame instead of
    # letting it attach to the group's first term.
    frame_negate: list[bool] = []
    pending_negate = False

    for token in tokens:
        lowered = token.lower()
        if lowered == "or":
            stack[-1].append("or")
            continue
        if token == "-":
            pending_negate = True
            continue
        if token == "(":
            stack.append([])
            frame_negate.append(pending_negate)
            pending_negate = False
            continue
        if token == ")":
            if len(stack) < 2:
                raise QueryError("Unbalanced ')'")
            terms = _flatten_or(stack.pop())
            if not terms:
                raise QueryError("Empty group '()'")
            if frame_negate.pop() or pending_negate:
                for term in terms:
                    term.negated = not term.negated
                pending_negate = False
            stack[-1].extend(terms)
            continue

        negated = pending_negate
        pending_negate = False
        body = token
        if body.startswith("-") and len(body) > 1:
            negated, body = True, body[1:]
        elif body.lower().startswith("not:") and len(body) > 4:
            negated, body = True, body[4:]

        field_name, value = _split_field(body)
        if field_name and field_name not in FIELDS:
            # "foo:bar" where foo isn't a field is still a valid tag name in many galleries;
            # keep it as a literal tag rather than erroring.
            parsed.warnings.append(f"Unknown field '{field_name}:' treated as tag '{body}'")
            stack[-1].append(Term(token, None, body.replace(":", "_"), negated))
            continue
        if field_name == "sort":
            parsed.sort = value.lower()
            continue
        if field_name == "seed":
            try:
                parsed.seed = int(value)
            except ValueError as exc:
                raise QueryError(f"seed must be an integer, got '{value}'") from exc
            continue
        if field_name and field_name != "tag":
            op, value = _split_op(value)
        else:
            op = None

        if not value:
            raise QueryError(f"Missing value for '{field_name}:'")
        stack[-1].append(Term(token, field_name, value, negated, op))

    if len(stack) != 1:
        raise QueryError("Unbalanced '('")
    if pending_negate:
        raise QueryError("Trailing '-' with nothing to negate")

    parsed.terms = _flatten_or(stack[0])
    if len(parsed.terms) > MAX_CLAUSES:
        raise QueryError(f"Too many clauses (max {MAX_CLAUSES})")
    return parsed


def _is_negated_group(item) -> bool:
    return isinstance(item, OrGroup) and item.negated


def _flatten_or(items: list) -> list[Term | OrGroup]:
    """Collapse a token list into clauses, merging anything joined by ``or``.

    A negated group is never merged into a larger OR: that would silently move the
    negation from the group to its members and change the meaning.
    """
    out: list[Term | OrGroup] = []
    i = 0
    while i < len(items):
        item = items[i]
        if item == "or":
            i += 1
            continue
        group = [item]
        while (
            i + 2 < len(items)
            and items[i + 1] == "or"
            and not _is_negated_group(group[-1])
            and not _is_negated_group(items[i + 2])
        ):
            group.append(items[i + 2])
            i += 2
        i += 1

        if len(group) == 1:
            out.append(group[0])
            continue
        flat: list[Term] = []
        for member in group:
            if isinstance(member, OrGroup):
                flat.extend(member.terms)
            else:
                flat.append(member)
        out.append(OrGroup(flat))
    return out


# --------------------------------------------------------------------------- resolution


@dataclass
class Resolved:
    tag_ids: list[int]
    series_ids: list[int]
    name: str
    found: bool


def resolve_tag(session: Session, name: str) -> Resolved:
    """Resolve a query term to tag ids, following aliases, merges, and series membership."""
    needle = name.lower().replace(" ", "_")
    tag = session.execute(select(Tag).where(func.lower(Tag.name) == needle)).scalar_one_or_none()
    if tag is None:
        tag = session.execute(
            select(Tag)
            .join(TagAlias, TagAlias.tag_id == Tag.id)
            .where(func.lower(TagAlias.alias) == needle)
        ).scalar_one_or_none()

    # Merged tags redirect to their survivor.
    seen: set[int] = set()
    while tag is not None and tag.merged_into_id and tag.id not in seen:
        seen.add(tag.id)
        tag = session.get(Tag, tag.merged_into_id)

    ids: list[int] = []
    series_ids: list[int] = []
    if tag is not None:
        ids.append(tag.id)
        if tag.category == TagCategory.series:
            # "searching a series includes its characters"
            series_ids.append(tag.id)
            ids.extend(
                session.execute(select(Tag.id).where(Tag.series_tag_id == tag.id)).scalars().all()
            )
        elif tag.series_tag_id:
            # Recorded for the UI breadcrumb; deliberately *not* expanded, or searching a
            # character would return every other character in its series.
            series_ids.append(tag.series_tag_id)
        ids.extend(
            session.execute(
                select(TagImplication.implied_tag_id).where(TagImplication.tag_id == tag.id)
            )
            .scalars()
            .all()
        )

    return Resolved(
        tag_ids=sorted(set(ids)),
        series_ids=sorted(set(series_ids)),
        name=tag.name if tag else name,
        found=tag is not None,
    )


# --------------------------------------------------------------------------- compilation


def _tag_exists(tag_ids: list[int], *, category: str | None = None) -> Select:
    # select(ImageTag.id), not count(): an aggregate always yields a row, which would
    # make EXISTS true even when nothing matched.
    stmt = (
        select(ImageTag.id)
        .where(ImageTag.image_id == Image.id)
        .where(ImageTag.status != "rejected")
        .where(ImageTag.tag_id.in_(tag_ids))
    )
    if category:
        stmt = stmt.where(
            select(Tag.id).where(Tag.id == ImageTag.tag_id, Tag.category == category).exists()
        )
    return stmt.exists()


def _character_exists(tag_ids: list[int]) -> Select:
    """Characters may come from confirmed detections as well as materialised tags."""
    from_tag = (
        select(ImageTag.id)
        .where(ImageTag.image_id == Image.id, ImageTag.tag_id.in_(tag_ids))
        .where(ImageTag.status != "rejected")
    ).exists()
    from_detection = (
        select(Detection.id)
        .where(Detection.image_id == Image.id)
        .where(Detection.character_tag_id.in_(tag_ids))
        .where(Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]))
    ).exists()
    return or_(from_tag, from_detection)


def _series_exists(series_ids: list[int]) -> Select:
    return (
        select(ImageTag.id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id == Image.id, Tag.series_tag_id.in_(series_ids))
        .where(ImageTag.status != "rejected")
    ).exists()


def _path_exists(condition) -> Select:
    """Match against any known path of the image (moves leave old rows behind)."""
    return (select(ImagePath.id).where(ImagePath.image_id == Image.id, condition)).exists()


def _parse_date(value: str) -> datetime:
    try:
        if len(value) == 4:
            return datetime(int(value), 1, 1, tzinfo=UTC)
        if len(value) == 7:
            return datetime(int(value[:4]), int(value[5:]), 1, tzinfo=UTC)
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise QueryError(f"Invalid date '{value}'") from exc


def _compare(column, op: str | None, value, as_date: bool = False):
    if as_date and isinstance(value, str):
        value = _parse_date(value)
    if op in (">", ">="):
        return column >= value if op == ">=" else column > value
    if op in ("<", "<="):
        return column <= value if op == "<=" else column < value
    if op == "=":
        return column == value
    return column == value


def _numeric_term(term: Term):
    try:
        return float(term.value)
    except ValueError as exc:
        raise QueryError(f"{term.field} expects a number, got '{term.value}'") from exc


def _size_term(term: Term):
    match = _SIZE_RE.match(term.value)
    if match:
        w, h = int(match.group(1)), int(match.group(2))
        return or_(
            and_(Image.width >= w, Image.height >= h)
            if term.op in (">", ">=", None)
            else and_(Image.width <= w, Image.height <= h)
        )
    # "size:5mb" / "size:>100000" -> bytes
    value = term.value.lower().strip()
    multiplier = 1
    for suffix, factor in (("kb", 1024), ("mb", 1024**2), ("gb", 1024**3)):
        if value.endswith(suffix):
            value, multiplier = value[: -len(suffix)], factor
            break
    try:
        number = float(value) * multiplier
    except ValueError as exc:
        raise QueryError(f"Invalid size '{term.value}'") from exc
    return _compare(Image.size_bytes, term.op, number)


def _like_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def rating_ceiling(level: str) -> tuple[str, ...]:
    """Every rating level at or below ``level`` (safe mode = up to the configured ceiling)."""
    if level not in RATING_LEVELS:
        raise QueryError(f"rating must be one of: {', '.join(RATING_LEVELS)}")
    return RATING_LEVELS[: RATING_LEVELS.index(level) + 1]


def rating_clause(rating_max: str | None):
    """Safe-mode ceiling; falls back to the configured default when not given per-request."""
    if rating_max is None and settings.safe_mode_default:
        rating_max = settings.safe_rating_ceiling
    if rating_max is None:
        return None
    return Image.rating.in_(rating_ceiling(rating_max))


def build_filters(session: Session, parsed: ParsedQuery, *, rating_max: str | None = None) -> list:
    """Compile parsed terms into SQLAlchemy boolean expressions (ANDed together)."""
    clauses: list = []

    def term_expression(term: Term):
        if term.field in (None, "tag"):
            resolved = resolve_tag(session, term.value)
            if not resolved.found:
                parsed.warnings.append(f"Unknown tag '{term.value}'")
                # Still allow literal matching so typos don't silently return everything.
                return _tag_exists([-1])
            parts = []
            if resolved.tag_ids:
                parts.append(_tag_exists(resolved.tag_ids))
            if resolved.series_ids:
                parts.append(_series_exists(resolved.series_ids))
            return or_(*parts) if parts else _tag_exists([-1])

        if term.field == "general":
            resolved = resolve_tag(session, term.value)
            return _tag_exists(resolved.tag_ids or [-1], category=TagCategory.general)

        if term.field == "character":
            resolved = resolve_tag(session, term.value)
            if not resolved.found:
                parsed.warnings.append(f"Unknown character '{term.value}'")
            if resolved.series_ids and not resolved.tag_ids:
                return _series_exists(resolved.series_ids)
            return _character_exists(resolved.tag_ids or [-1])

        if term.field == "characters":
            op = term.op or ">="
            count = (
                select(func.count(func.distinct(Detection.character_tag_id)))
                .where(Detection.image_id == Image.id)
                .where(Detection.character_tag_id.isnot(None))
                .where(Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]))
                .scalar_subquery()
            )
            return _compare(count, op, int(_numeric_term(term)))

        if term.field == "series":
            series = session.execute(
                select(Tag).where(
                    func.lower(Tag.name) == term.value.lower(),
                    Tag.category == TagCategory.series,
                )
            ).scalar_one_or_none()
            if series is None:
                parsed.warnings.append(f"Unknown series '{term.value}'")
                return _series_exists([-1])
            tag_ids = list(
                session.execute(select(Tag.id).where(Tag.series_tag_id == series.id))
                .scalars()
                .all()
            )
            parts = [_series_exists([series.id])]
            if tag_ids:
                parts.append(_tag_exists(tag_ids))
            return or_(*parts)

        if term.field == "artist":
            resolved = resolve_tag(session, term.value)
            if not resolved.found:
                parsed.warnings.append(f"Unknown artist '{term.value}'")
            return _tag_exists(resolved.tag_ids or [-1], category=TagCategory.artist)

        if term.field == "rating":
            value = term.value.lower()
            allowed = rating_ceiling(value)
            if term.op in ("<", "<="):
                return Image.rating.in_(allowed)
            if term.op in (">", ">="):
                return Image.rating.in_(RATING_LEVELS[RATING_LEVELS.index(value) :])
            return Image.rating == value

        if term.field == "folder":
            pattern = _like_escape(term.value)
            return _path_exists(ImagePath.path.like(f"{pattern}%"))

        if term.field == "path":
            pattern = _like_escape(term.value)
            return _path_exists(ImagePath.path.like(f"%{pattern}%"))

        if term.field == "name":
            pattern = _like_escape(term.value)
            return _path_exists(ImagePath.path.like(f"%{pattern}%"))

        if term.field == "date":
            return _path_exists(_compare(ImagePath.mtime, term.op, term.value, as_date=True))

        if term.field == "added":
            return _compare(Image.added_at, term.op, term.value, as_date=True)

        if term.field == "size":
            return _size_term(term)

        if term.field == "width":
            return _compare(Image.width, term.op, int(_numeric_term(term)))
        if term.field == "height":
            return _compare(Image.height, term.op, int(_numeric_term(term)))
        if term.field == "pixels":
            return _compare(Image.width * Image.height, term.op, _numeric_term(term))

        if term.field == "id":
            return Image.id == int(_numeric_term(term))

        if term.field == "fav":
            if term.value.lower() not in ("true", "1", "yes"):
                raise QueryError("fav expects true")
            return Image.favorite.is_(True)

        if term.field == "missing":
            flag = _path_exists(ImagePath.flag == PathFlag.missing)
            return flag if term.value.lower() in ("true", "1", "yes") else ~flag

        raise QueryError(f"Unsupported field '{term.field}'")

    def wrap(term, expr):
        return ~expr if term.negated else expr

    for item in parsed.terms:
        if isinstance(item, OrGroup):
            parts = []
            for sub in item.terms:
                if isinstance(sub, OrGroup):
                    continue
                parts.append(term_expression(sub))
            expr = or_(*parts) if parts else True
            clauses.append(wrap(item, expr))
        else:
            clauses.append(wrap(item, term_expression(item)))

    ceiling = rating_clause(rating_max)
    if ceiling is not None:
        clauses.append(ceiling)

    return clauses


# Sorting by file date or path needs the image's *current* path, which lives in image_paths.
# A correlated scalar subquery keeps that a filterable/orderable expression rather than a
# join that would multiply rows.
_latest_mtime = (
    select(func.max(ImagePath.mtime))
    .where(ImagePath.image_id == Image.id)
    .correlate(Image)
    .scalar_subquery()
)
_first_path = (
    select(func.min(ImagePath.path))
    .where(ImagePath.image_id == Image.id)
    .correlate(Image)
    .scalar_subquery()
)

SORTS: dict[str, tuple] = {
    # expression, ascending
    "newest": (_latest_mtime, False),
    "oldest": (_latest_mtime, True),
    "added": (Image.added_at, False),
    "added_asc": (Image.added_at, True),
    "name": (_first_path, True),
    "path": (_first_path, True),
    "size": (Image.size_bytes, False),
    "width": (Image.width, False),
    "id": (Image.id, True),
}

# Knuth multiplicative hash: deterministic pseudo-random ordering that works on both
# Postgres and SQLite (unlike md5/random()), so a seeded "random" page stays stable.
_HASH_MUL = 2654435761
_HASH_MOD = 4294967291


def _random_key(seed: int):
    return func.mod(cast(Image.id, BigInteger) * _HASH_MUL + int(seed), _HASH_MOD)


def _sort_spec(parsed: ParsedQuery) -> tuple[list, bool]:
    """Return (ORDER BY expressions, ascending)."""
    sort = parsed.sort or "newest"
    if sort in ("random", "random_seed"):
        return [_random_key(parsed.seed or 0).asc(), Image.id.asc()], True
    if sort not in SORTS:
        raise QueryError(f"Unknown sort '{sort}'. Try: {', '.join(sorted(SORTS))}")
    column, ascending = SORTS[sort]
    order = column.asc() if ascending else column.desc()
    tie = Image.id.asc() if ascending else Image.id.desc()
    return [order, tie], ascending


def apply_sort(stmt: Select, parsed: ParsedQuery) -> Select:
    order, _ascending = _sort_spec(parsed)
    return stmt.order_by(*order)


def encode_cursor(row: Image, parsed: ParsedQuery, offset: int) -> str:
    """Opaque "next page" token. Keyset for the id sort, offset for everything else."""
    payload: dict = {"off": offset + 1, "sort": parsed.sort or "newest"}
    if (parsed.sort or "newest") == "id":
        payload["id"] = row.id
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def decode_cursor(cursor: str | None) -> dict | None:
    if not cursor:
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
    except (ValueError, binascii.Error) as exc:
        raise QueryError("Invalid cursor") from exc
    if not isinstance(data, dict):
        raise QueryError("Invalid cursor")
    return data


def apply_cursor(stmt: Select, parsed: ParsedQuery, cursor: str | None) -> Select:
    data = decode_cursor(cursor)
    if not data:
        return stmt
    if (parsed.sort or "newest") == "id" and data.get("id") is not None:
        return stmt.where(Image.id > int(data["id"]))
    return stmt.offset(int(data.get("off", 0)))


def search_statement(
    session: Session,
    parsed: ParsedQuery,
    cursor: str | None = None,
    *,
    rating_max: str | None = None,
) -> Select:
    filters = build_filters(session, parsed, rating_max=rating_max)
    stmt = select(Image)
    if filters:
        stmt = stmt.where(and_(*filters))
    stmt = apply_cursor(stmt, parsed, cursor)
    return apply_sort(stmt, parsed)


def count_matches(session: Session, parsed: ParsedQuery, *, rating_max: str | None = None) -> int:
    filters = build_filters(session, parsed, rating_max=rating_max)
    stmt = select(func.count()).select_from(Image)
    if filters:
        stmt = stmt.where(and_(*filters))
    return int(session.execute(stmt).scalar_one())


def autocomplete(session: Session, prefix: str, *, limit: int = 10) -> list[dict]:
    """Tag suggestions with live match counts, for the search box."""
    prefix = (prefix or "").lower().replace(" ", "_")
    if not prefix:
        return []

    rows = session.execute(
        select(Tag, TagCount.total)
        .outerjoin(TagCount, TagCount.tag_id == Tag.id)
        .where(func.lower(Tag.name).like(f"{prefix}%"))
        .order_by(func.coalesce(TagCount.total, 0).desc(), Tag.name)
        .limit(limit)
    ).all()

    out = [
        {
            "name": tag.name,
            "category": tag.category,
            "usage": int(total or 0),
            # A field prefix is only useful for the fields the grammar actually supports.
            "prefix": f"{tag.category}:"
            if tag.category in ("character", "artist", "series")
            else "",
        }
        for tag, total in rows
    ]
    aliases = session.execute(
        select(TagAlias, Tag)
        .join(Tag, Tag.id == TagAlias.tag_id)
        .where(func.lower(TagAlias.alias).like(f"{prefix}%"))
        .limit(limit)
    ).all()
    for alias, tag in aliases:
        out.append(
            {
                "name": alias.alias,
                "category": tag.category,
                "usage": 0,
                "prefix": f"{tag.category}:"
                if tag.category in ("character", "artist", "series")
                else "",
                "alias_of": tag.name,
            }
        )
    return out[:limit]

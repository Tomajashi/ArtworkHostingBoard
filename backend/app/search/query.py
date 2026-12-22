"""Booru-style query language: tokenizer, parser, and SQLAlchemy compiler.

Supported (spec §7)::

    rem blue_hair -solo
    character:rem artist:wamp series:re_zero
    (smile or laughing) -rating:explicit
    characters:>=2  people:3  rating:safe  folder:pixiv/2024  date:>2024-01-01
    size:>1920x1080  size:>2mb  fav:true  dup:true  missing:true
    source:found|none|searched   (SauceNAO reverse search results)
    sort:newest|oldest|added|added_asc|size|width|name|id|random|random_seed  seed:42

Aliases and implications are honoured: a term that resolves to a series tag matches every
image carrying any character of that series, and searching ``b`` also finds images tagged
with any ``a`` that implies ``b``.

Pagination is keyset-only (spec section 4: no OFFSET at 100k+ images): the cursor carries
the last row's sort value and id.
"""

from __future__ import annotations

import base64
import binascii
import json
import random
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import BigInteger, Select, and_, case, cast, func, or_, select
from sqlalchemy.orm import Session

from app.enums import PathFlag, SeriesMemberStatus, TagCategory, TagStatus
from app.models import (
    Image,
    ImagePath,
    ImageTag,
    ReverseSearch,
    SeriesImage,
    Tag,
    TagAlias,
    TagCount,
    TagImplication,
)
from app.pipeline.scope import in_scope_clause
from app.settings import settings

MAX_CLAUSES = 64

# WD14's four rating heads, ordered by how permissive a viewing context they allow.
RATING_LEVELS = ("general", "sensitive", "questionable", "explicit")
# booru shorthands: Danbooru's g/s/q/e, and the older "safe"
RATING_ALIASES = {
    "g": "general",
    "safe": "general",
    "sfw": "general",
    "s": "sensitive",
    "q": "questionable",
    "e": "explicit",
    "nsfw": "explicit",
}

FIELDS = {
    "tag",
    "general",
    "character",
    "characters",
    "people",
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
    "dup",
    "missing",
    "trashed",
    "type",
    "source",
    "pages",
    "sort",
    "seed",
}

_COMPARATORS = (">=", "<=", ">", "<", "=")
_SIZE_RE = re.compile(r"^(\d+)\s*[xX*]\s*(\d+)$")


class QueryError(ValueError):
    """Raised for malformed queries; surfaced to the UI as a 400."""


class CursorError(QueryError):
    """Raised for malformed pagination cursors; surfaced as a 422."""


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


def normalize_rating(value: str) -> str:
    value = value.strip().lower()
    return RATING_ALIASES.get(value, value)


def tokenize(text: str) -> list[str]:
    """Split on whitespace; parentheses at the edges of a word open and close groups.

    ``-(a or b)`` yields ``-``, ``(``, ``a`` ... and a leading ``-`` token negates whatever
    clause comes next. Parentheses *inside* a word belong to the tag: Danbooru character
    names are ``rem_(re:zero)``, and splitting those made every such character
    unsearchable. A trailing ``)`` closes a group only when the word has no ``(`` of its
    own to pair it with, so ``(rem_(re:zero) or ram_(re:zero))`` reads as intended.
    """
    tokens: list[str] = []
    for word in (text or "").split():
        while True:
            if word.startswith("("):
                tokens.append("(")
                word = word[1:]
            elif word.startswith("-("):
                tokens.append("-")
                word = word[1:]
            else:
                break
        closing = 0
        while word.endswith(")") and word.count(")") > word.count("("):
            word = word[:-1]
            closing += 1
        if word:
            tokens.append(word)
        tokens.extend(")" * closing)
    return tokens


def _split_field(token: str) -> tuple[str | None, str]:
    # A leading colon is an emoticon tag (":d", ":3"), not an empty field name.
    if ":" not in token or token.startswith(":"):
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
            negate = frame_negate.pop() or pending_negate
            pending_negate = False
            if negate:
                if len(terms) == 1 and isinstance(terms[0], Term) or len(terms) == 1:
                    terms[0].negated = not terms[0].negated
                    stack[-1].append(terms[0])
                elif all(isinstance(t, Term) for t in terms):
                    # -(a b): NOT (a AND b) == (-a or -b)
                    for term in terms:
                        term.negated = not term.negated
                    stack[-1].append(OrGroup(list(terms)))
                else:
                    raise QueryError(
                        "Negating a group that mixes AND and OR is not supported; "
                        "split it into separate -( ... ) groups"
                    )
            else:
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
            # "foo:bar" where foo isn't a field is a tag name: "re:zero", "rem_(re:zero)".
            # Keep it verbatim; resolve_tag also tries the underscore spelling.
            stack[-1].append(Term(token, None, body, negated))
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


_SPECIFICITY = case(
    (Tag.category == TagCategory.character, 0),
    (Tag.category == TagCategory.artist, 1),
    (Tag.category == TagCategory.series, 2),
    (Tag.category == TagCategory.general, 3),
    else_=4,
)


def _lookup(session: Session, needle: str, category: TagCategory | None) -> Tag | None:
    stmt = select(Tag).where(func.lower(Tag.name) == needle)
    if category is not None:
        stmt = stmt.where(Tag.category == category)
    tag = session.execute(stmt.order_by(_SPECIFICITY, Tag.id).limit(1)).scalar_one_or_none()
    if tag is None:
        stmt = (
            select(Tag)
            .join(TagAlias, TagAlias.tag_id == Tag.id)
            .where(func.lower(TagAlias.alias) == needle)
        )
        if category is not None:
            stmt = stmt.where(Tag.category == category)
        tag = session.execute(stmt.order_by(_SPECIFICITY, Tag.id).limit(1)).scalar_one_or_none()
    return tag


def _implying(session: Session, tag_ids: set[int]) -> set[int]:
    """Every tag that (transitively) implies one of ``tag_ids``."""
    found: set[int] = set()
    frontier = set(tag_ids)
    for _depth in range(8):  # implication chains are short; the cap guards against cycles
        if not frontier:
            break
        rows = set(
            session.execute(
                select(TagImplication.tag_id).where(TagImplication.implied_tag_id.in_(frontier))
            ).scalars()
        )
        frontier = rows - found - tag_ids
        found |= rows
    return found


def _name_tokens(value: str) -> list[str]:
    return [tok for tok in re.split(r"[\s_]+", (value or "").strip().lower()) if tok]


def _swapped_character_names(needle: str) -> list[str]:
    """Return word-order variants of a character name, preserving any ``_(series)`` suffix."""
    match = re.match(r"^(.+?)_(\([^()]+\))$", needle)
    base, suffix = (match.group(1), f"_{match.group(2)}") if match else (needle, "")
    parts = [p for p in base.split("_") if p]
    if len(parts) == 2:
        swapped = f"{parts[1]}_{parts[0]}{suffix}"
        return [swapped] if swapped != needle else []
    if len(parts) == 3:
        candidates = [
            f"{parts[2]}_{parts[0]}_{parts[1]}{suffix}",
            f"{parts[1]}_{parts[2]}_{parts[0]}{suffix}",
            f"{parts[2]}_{parts[1]}_{parts[0]}{suffix}",
        ]
        return list(dict.fromkeys(c for c in candidates if c != needle))
    return []


def token_like_clause(column, query: str):
    """Match ``column`` when every whitespace/underscore-separated token in ``query`` appears."""
    tokens = _name_tokens(query)
    if not tokens:
        return None
    lowered = func.lower(column)
    return and_(*(lowered.like(f"%{_like_escape(tok)}%", escape="\\") for tok in tokens))


def _characters_with_series_suffix(session: Session, needle: str) -> set[int]:
    """Every character tag whose name carries ``_(<needle>)`` at the end."""
    cleaned = needle.strip().lower().replace(" ", "_")
    if not cleaned:
        return set()
    pattern = f"%_({_like_escape(cleaned)})"
    return set(
        session.execute(
            select(Tag.id).where(
                Tag.category == TagCategory.character,
                Tag.merged_into_id.is_(None),
                func.lower(Tag.name).like(pattern, escape="\\"),
            )
        ).scalars()
    )


def resolve_tag(session: Session, name: str, category: TagCategory | None = None) -> Resolved:
    """Resolve a query term to tag ids, following aliases, merges, implications and series."""
    needle = name.lower().replace(" ", "_")
    tag = _lookup(session, needle, category)
    if tag is None and ":" in needle:
        tag = _lookup(session, needle.replace(":", "_"), category)
    if tag is None and category in (None, TagCategory.character):
        for variant in _swapped_character_names(needle):
            tag = _lookup(session, variant, TagCategory.character)
            if tag is not None:
                break

    # Merged tags redirect to their survivor.
    seen: set[int] = set()
    while tag is not None and tag.merged_into_id and tag.id not in seen:
        seen.add(tag.id)
        tag = session.get(Tag, tag.merged_into_id)

    ids: set[int] = set()
    series_ids: list[int] = []
    if tag is not None:
        ids.add(tag.id)
        if tag.category == TagCategory.series:
            # "searching a series includes its characters"
            series_ids.append(tag.id)
            ids.update(
                session.execute(select(Tag.id).where(Tag.series_tag_id == tag.id)).scalars().all()
            )
            ids |= _characters_with_series_suffix(session, tag.name)
            if tag.name != needle:
                ids |= _characters_with_series_suffix(session, needle)
        # booru semantics: a -> b means every a is also a b, so searching b includes a.
        ids |= _implying(session, ids)
    elif category in (None, TagCategory.series):
        # Even without a separate series tag row, match characters carrying _(series) in their name.
        suffix_ids = _characters_with_series_suffix(session, needle)
        if suffix_ids:
            ids |= suffix_ids
            ids |= _implying(session, ids)

    return Resolved(
        tag_ids=sorted(ids),
        series_ids=series_ids,
        name=tag.name if tag else name,
        found=bool(tag is not None or ids),
    )


# --------------------------------------------------------------------------- compilation


def _tag_exists(tag_ids: list[int], *, category: str | None = None):
    # Only confirmed links count: suggestions live in the review queue until a human (or a
    # high-confidence match) confirms them. select(id), not count(): an aggregate always
    # yields a row, which would make EXISTS true even when nothing matched.
    stmt = (
        select(ImageTag.id)
        .where(ImageTag.image_id == Image.id)
        .where(ImageTag.status == TagStatus.confirmed)
        .where(ImageTag.tag_id.in_(tag_ids))
    )
    if category:
        stmt = stmt.where(
            select(Tag.id).where(Tag.id == ImageTag.tag_id, Tag.category == category).exists()
        )
    return stmt.exists()


def _series_exists(series_ids: list[int]):
    return (
        select(ImageTag.id)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(ImageTag.image_id == Image.id, Tag.series_tag_id.in_(series_ids))
        .where(ImageTag.status == TagStatus.confirmed)
    ).exists()


def _path_exists(condition):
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
        raise QueryError(f"Invalid date '{value}' (use YYYY, YYYY-MM or YYYY-MM-DD)") from exc


def _compare(column, op: str | None, value):
    if op == ">":
        return column > value
    if op == ">=":
        return column >= value
    if op == "<":
        return column < value
    if op == "<=":
        return column <= value
    return column == value


def _numeric_term(term: Term) -> float:
    try:
        return float(term.value)
    except ValueError as exc:
        raise QueryError(f"{term.field} expects a number, got '{term.value}'") from exc


def _size_term(term: Term):
    match = _SIZE_RE.match(term.value)
    if match:
        w, h = int(match.group(1)), int(match.group(2))
        if term.op in ("<", "<="):
            return and_(Image.width <= w, Image.height <= h)
        if term.op in (">", ">=", None):
            return and_(Image.width >= w, Image.height >= h)
        return and_(Image.width == w, Image.height == h)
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


def _truthy(value: str) -> bool:
    return value.lower() in ("true", "1", "yes", "y")


def library_prefix(value: str) -> str:
    """``pixiv/2024`` -> ``/library/pixiv/2024`` (absolute container paths pass through)."""
    root = str(settings.library_path).replace("\\", "/").rstrip("/")
    value = value.replace("\\", "/").strip()
    if value.startswith(root + "/") or value == root:
        return value
    return f"{root}/{value.lstrip('/')}"


def rating_ceiling(level: str) -> tuple[str, ...]:
    """Every rating level at or below ``level`` (safe mode = up to the configured ceiling)."""
    level = normalize_rating(level)
    if level not in RATING_LEVELS:
        raise QueryError(f"rating must be one of: {', '.join(RATING_LEVELS)} (or safe/g/s/q/e)")
    return RATING_LEVELS[: RATING_LEVELS.index(level) + 1]


_UNSET: Any = object()


def rating_clause(rating_max: Any = _UNSET):
    """Safe-mode ceiling; falls back to the configured default only when omitted."""
    if rating_max is _UNSET:
        rating_max = settings.safe_rating_ceiling if settings.safe_mode_default else None
    if rating_max is None:
        return None
    return Image.rating.in_(rating_ceiling(rating_max))


def build_filters(session: Session, parsed: ParsedQuery, *, rating_max: Any = _UNSET) -> list:
    """Compile parsed terms into SQLAlchemy boolean expressions (ANDed together)."""
    clauses: list = []

    def term_expression(term: Term):
        if term.field in (None, "tag"):
            resolved = resolve_tag(session, term.value)
            if not resolved.found:
                parsed.warnings.append(f"Unknown tag '{term.value}'")
                return _tag_exists([-1])  # typos must not silently return everything
            parts = [_tag_exists(resolved.tag_ids)]
            if resolved.series_ids:
                parts.append(_series_exists(resolved.series_ids))
            return or_(*parts)

        if term.field == "general":
            resolved = resolve_tag(session, term.value, TagCategory.general)
            return _tag_exists(resolved.tag_ids or [-1], category=TagCategory.general)

        if term.field == "character":
            resolved = resolve_tag(session, term.value, TagCategory.character)
            if not resolved.found:
                resolved = resolve_tag(session, term.value, TagCategory.series)
            if not resolved.found:
                parsed.warnings.append(f"Unknown character '{term.value}'")
            if resolved.series_ids:
                return or_(
                    _tag_exists(resolved.tag_ids or [-1]), _series_exists(resolved.series_ids)
                )
            return _tag_exists(resolved.tag_ids or [-1])

        if term.field == "characters":
            # Distinct confirmed characters on the image, from any source.
            count = (
                select(func.count(func.distinct(ImageTag.tag_id)))
                .join(Tag, Tag.id == ImageTag.tag_id)
                .where(ImageTag.image_id == Image.id)
                .where(ImageTag.status == TagStatus.confirmed)
                .where(Tag.category == TagCategory.character)
                .scalar_subquery()
            )
            return _compare(count, term.op or "=", int(_numeric_term(term)))

        if term.field == "people":
            return _compare(Image.person_count, term.op or "=", int(_numeric_term(term)))

        if term.field == "series":
            resolved = resolve_tag(session, term.value, TagCategory.series)
            if not resolved.found:
                parsed.warnings.append(f"Unknown series '{term.value}'")
                return _tag_exists([-1])
            return or_(_tag_exists(resolved.tag_ids), _series_exists(resolved.series_ids))

        if term.field == "artist":
            resolved = resolve_tag(session, term.value, TagCategory.artist)
            if not resolved.found:
                parsed.warnings.append(f"Unknown artist '{term.value}'")
            return _tag_exists(resolved.tag_ids or [-1], category=TagCategory.artist)

        if term.field == "rating":
            value = normalize_rating(term.value)
            allowed = rating_ceiling(value)
            if term.op in ("<", "<="):
                return Image.rating.in_(allowed if term.op == "<=" else allowed[:-1] or ("",))
            if term.op in (">", ">="):
                above = RATING_LEVELS[RATING_LEVELS.index(value) :]
                return Image.rating.in_(above if term.op == ">=" else above[1:] or ("",))
            return Image.rating == value

        if term.field == "folder":
            # Written relative to the library ("pixiv/2024"); container paths work too.
            prefix = library_prefix(term.value).rstrip("/") + "/"
            pattern = _like_escape(prefix)
            return _path_exists(ImagePath.path.like(f"{pattern}%", escape="\\"))

        if term.field in ("path", "name"):
            pattern = _like_escape(term.value)
            return _path_exists(ImagePath.path.like(f"%{pattern}%", escape="\\"))

        if term.field == "date":
            # file modification time (epoch seconds, newest across the image's paths)
            moment = _parse_date(term.value).timestamp()
            if term.op is None:
                span = {4: 366, 7: 31}.get(len(term.value), 1) * 86400
                return and_(Image.file_mtime >= moment, Image.file_mtime < moment + span)
            return _compare(Image.file_mtime, term.op, moment)

        if term.field == "added":
            moment = _parse_date(term.value)
            return _compare(Image.added_at, term.op or ">=", moment)

        if term.field == "size":
            return _size_term(term)

        if term.field == "width":
            return _compare(Image.width, term.op, int(_numeric_term(term)))
        if term.field == "height":
            return _compare(Image.height, term.op, int(_numeric_term(term)))
        if term.field == "pixels":
            return _compare(Image.width * Image.height, term.op, _numeric_term(term))

        if term.field == "id":
            return _compare(Image.id, term.op, int(_numeric_term(term)))

        if term.field == "fav":
            return Image.favorite.is_(_truthy(term.value))

        if term.field == "dup":
            return Image.dup_group.isnot(None) if _truthy(term.value) else Image.dup_group.is_(None)

        if term.field == "trashed":
            return (
                Image.trashed_at.isnot(None) if _truthy(term.value) else Image.trashed_at.is_(None)
            )

        if term.field == "type":  # type:video / type:image
            kind = term.value.lower().rstrip("s")
            if kind not in ("video", "image"):
                raise QueryError("type: must be video or image")
            return Image.media_kind == kind

        if term.field == "missing":
            ok = _path_exists(ImagePath.flag == PathFlag.ok)
            return ~ok if _truthy(term.value) else ok

        if term.field == "pages":  # pages:yes = in an image series (comic pages, posts)
            in_series = (
                select(SeriesImage.id)
                .where(
                    SeriesImage.image_id == Image.id,
                    SeriesImage.status == SeriesMemberStatus.member,
                )
                .exists()
            )
            return in_series if _truthy(term.value) else ~in_series

        if term.field == "source":  # source:found / source:none / source:searched
            value = term.value.lower()
            searched = select(ReverseSearch.id).where(ReverseSearch.image_id == Image.id)
            found = searched.where(
                ReverseSearch.top_similarity >= settings.saucenao_min_similarity
            ).exists()
            if value == "searched":
                return searched.exists()
            if value in ("found", "match") or _truthy(value):
                return found
            if value in ("none", "no", "false", "0"):
                return and_(searched.exists(), ~found)
            raise QueryError("source: must be found, none or searched")

        raise QueryError(f"Unsupported field '{term.field}'")

    def wrap(term, expr):
        return ~expr if term.negated else expr

    for item in parsed.terms:
        if isinstance(item, OrGroup):
            parts = [wrap(sub, term_expression(sub)) for sub in item.terms]
            expr = or_(*parts) if parts else True
            clauses.append(~expr if item.negated else expr)
        else:
            clauses.append(wrap(item, term_expression(item)))

    # Trashed duplicates disappear from browsing unless asked for explicitly.
    if not any(isinstance(item, Term) and item.field == "trashed" for item in parsed.terms):
        clauses.append(Image.trashed_at.is_(None))
    # So does art outside the "folders to index" (Settings -> Library).
    scope = in_scope_clause()
    if scope is not None:
        clauses.append(scope)

    ceiling = rating_clause(rating_max)
    if ceiling is not None:
        clauses.append(ceiling)

    return clauses


# --------------------------------------------------------------------------- sorting / cursors

# name -> (expression, ascending, cursor value kind)
SORTS: dict[str, tuple[Any, bool, str]] = {
    "newest": (Image.file_mtime, False, "float"),
    "oldest": (Image.file_mtime, True, "float"),
    # ids are assigned when a file is first indexed, so id order *is* "date added"
    "added": (Image.id, False, "int"),
    "added_asc": (Image.id, True, "int"),
    "name": (Image.primary_path, True, "str"),
    "path": (Image.primary_path, True, "str"),
    "size": (Image.size_bytes, False, "int"),
    "width": (Image.width, False, "int"),
    "id": (Image.id, True, "int"),
}

# Knuth multiplicative hash: deterministic pseudo-random ordering that works on both
# Postgres and SQLite (unlike md5/random()), so a seeded "random" page stays stable.
_HASH_MUL = 2654435761
_HASH_MOD = 4294967291


def _random_key(seed: int):
    return func.mod(cast(Image.id, BigInteger) * _HASH_MUL + int(seed), _HASH_MOD)


def sort_spec(parsed: ParsedQuery) -> tuple[Any, bool, str]:
    """(sort expression, ascending, value kind) for the parsed query."""
    sort = parsed.sort or "newest"
    if sort in ("random", "random_seed"):
        if parsed.seed is None:
            parsed.seed = random.randint(1, 2**31 - 1)  # carried in the cursor
        return _random_key(parsed.seed), True, "int"
    if sort not in SORTS:
        raise QueryError(f"Unknown sort '{sort}'. Try: {', '.join(sorted(SORTS))}, random")
    return SORTS[sort]


def _encode_value(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if kind == "datetime":
        return value.isoformat() if hasattr(value, "isoformat") else str(value)
    if kind == "float":
        return float(value)
    if kind == "int":
        return int(value)
    return str(value)


def _decode_value(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if kind == "datetime":
        try:
            return datetime.fromisoformat(str(value))
        except ValueError as exc:
            raise CursorError("Invalid cursor") from exc
    if kind == "float":
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise CursorError("Invalid cursor") from exc
        return num
    if kind == "int":
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CursorError("Invalid cursor") from exc
    return str(value)


def encode_cursor(row: Image, sort_value: Any, parsed: ParsedQuery) -> str:
    """Opaque "next page" token: (sort, seed, last sort value, last id)."""
    _expr, _asc, kind = sort_spec(parsed)
    payload = {
        "s": parsed.sort or "newest",
        "seed": parsed.seed,
        "v": _encode_value(sort_value, kind),
        "id": int(row.id),
    }
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def decode_cursor(cursor: str | None) -> dict | None:
    if not cursor:
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise CursorError("Invalid cursor") from exc
    if not isinstance(data, dict) or "id" not in data:
        raise CursorError("Invalid cursor")
    return data


def apply_cursor(stmt: Select, parsed: ParsedQuery, cursor: str | None) -> Select:
    data = decode_cursor(cursor)
    if not data:
        return stmt
    if data.get("s") != (parsed.sort or "newest"):
        raise CursorError("Cursor does not belong to this sort order")
    if data.get("seed") is not None:
        try:
            parsed.seed = int(data["seed"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise CursorError("Invalid cursor") from exc
    expr, ascending, kind = sort_spec(parsed)
    value = _decode_value(data.get("v"), kind)
    try:
        last_id = int(data["id"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise CursorError("Invalid cursor") from exc
    if ascending:
        return stmt.where(or_(expr > value, and_(expr == value, Image.id > last_id)))
    return stmt.where(or_(expr < value, and_(expr == value, Image.id < last_id)))


def apply_sort(stmt: Select, parsed: ParsedQuery) -> Select:
    expr, ascending, _kind = sort_spec(parsed)
    if ascending:
        return stmt.order_by(expr.asc(), Image.id.asc())
    return stmt.order_by(expr.desc(), Image.id.desc())


def search_statement(
    session: Session,
    parsed: ParsedQuery,
    cursor: str | None = None,
    *,
    rating_max: Any = _UNSET,
) -> Select:
    """``SELECT image, sort_key ...``; ``.scalars()`` still yields the Image rows."""
    filters = build_filters(session, parsed, rating_max=rating_max)
    if cursor:
        data = decode_cursor(cursor)
        if data and data.get("seed") is not None:
            try:
                parsed.seed = int(data["seed"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise CursorError("Invalid cursor") from exc
    expr, _asc, _kind = sort_spec(parsed)
    stmt = select(Image, expr.label("sort_key"))
    if filters:
        stmt = stmt.where(and_(*filters))
    stmt = apply_cursor(stmt, parsed, cursor)
    return apply_sort(stmt, parsed)


def count_matches(
    session: Session,
    parsed: ParsedQuery,
    *,
    rating_max: Any = _UNSET,
    cap: int | None = None,
) -> int:
    filters = build_filters(session, parsed, rating_max=rating_max)
    if cap is not None:
        inner = select(Image.id)
        if filters:
            inner = inner.where(and_(*filters))
        inner = inner.limit(cap + 1).subquery()
        return int(session.execute(select(func.count()).select_from(inner)).scalar_one())
    stmt = select(func.count()).select_from(Image)
    if filters:
        stmt = stmt.where(and_(*filters))
    return int(session.execute(stmt).scalar_one())


# --------------------------------------------------------------------------- autocomplete

_PREFIXED = ("character", "artist", "series")


def autocomplete(session: Session, prefix: str, *, limit: int = 10) -> list[dict]:
    """Tag suggestions with live match counts, for the search box."""
    prefix = (prefix or "").strip().lower().replace(" ", "_")
    category: TagCategory | None = None
    if ":" in prefix:
        field_name, _, rest = prefix.partition(":")
        if field_name in _PREFIXED:
            category, prefix = TagCategory(field_name), rest
    if not prefix:
        return []
    pattern = _like_escape(prefix) + "%"
    tokens = _name_tokens(prefix)

    direct_match = func.lower(Tag.name).like(pattern, escape="\\")
    if len(tokens) >= 2:
        char_word_match = and_(
            Tag.category == TagCategory.character,
            *(func.lower(Tag.name).like(f"%{_like_escape(tok)}%", escape="\\") for tok in tokens),
        )
    else:
        char_word_match = and_(
            Tag.category == TagCategory.character,
            or_(
                func.lower(Tag.name).like(f"%_{_like_escape(tokens[0])}%", escape="\\"),
                func.lower(Tag.name).like(f"%({_like_escape(tokens[0])}%", escape="\\"),
            ),
        )
    match_expr = (
        or_(direct_match, char_word_match)
        if category in (None, TagCategory.character)
        else direct_match
    )

    stmt = (
        select(Tag, TagCount.total)
        .outerjoin(TagCount, TagCount.tag_id == Tag.id)
        .where(match_expr)
        .where(Tag.merged_into_id.is_(None))
    )
    if category is not None:
        stmt = stmt.where(Tag.category == category)
    prefix_rank = case((direct_match, 0), else_=1)
    rows = session.execute(
        stmt.order_by(prefix_rank, func.coalesce(TagCount.total, 0).desc(), Tag.name).limit(limit)
    ).all()

    def entry(name: str, tag: Tag, usage: int, alias_of: str | None = None) -> dict:
        cat = tag.category.value
        item = {
            "name": name,
            "category": cat,
            "usage": usage,
            # A field prefix is only useful for the fields the grammar actually supports.
            "prefix": f"{cat}:" if cat in _PREFIXED else "",
        }
        if alias_of:
            item["alias_of"] = alias_of
        return item

    out = [entry(tag.name, tag, int(total or 0)) for tag, total in rows]
    seen = {item["name"] for item in out}
    alias_stmt = (
        select(TagAlias, Tag, TagCount.total)
        .join(Tag, Tag.id == TagAlias.tag_id)
        .outerjoin(TagCount, TagCount.tag_id == Tag.id)
        .where(func.lower(TagAlias.alias).like(pattern, escape="\\"))
    )
    if category is not None:
        alias_stmt = alias_stmt.where(Tag.category == category)
    for alias, tag, total in session.execute(alias_stmt.limit(limit)).all():
        if tag.name in seen:
            continue
        # Insert the canonical name (what the search understands), show the alias as a hint.
        out.append(entry(tag.name, tag, int(total or 0), alias_of=alias.alias))
        seen.add(tag.name)
    out.sort(
        key=lambda item: (
            0
            if item["name"].lower().startswith(prefix)
            or (item.get("alias_of") or "").lower().startswith(prefix)
            else 1,
            -item["usage"],
            item["name"],
        )
    )
    return out[:limit]

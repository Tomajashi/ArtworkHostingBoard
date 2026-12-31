"""Tag rows, threshold application, and denormalised counts.

Raw WD14 scores are stored verbatim in `image_scores`; `image_tags` is the materialised
view at the *current* thresholds. That split is what lets thresholds be retuned without
re-running inference (see docs/adr/0001-store-raw-scores.md).

Human decisions win everywhere in this module: a tag a person removed is kept as a
``rejected`` row so no later model run, import or re-assignment can put it back.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import case, delete, event, func, insert, select, update
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..enums import DetectionStatus, TagCategory, TagSource, TagStatus
from ..models import Detection, Image, ImageScore, ImageTag, Tag, TagAlias, TagCount
from ..settings import settings

log = logging.getLogger(__name__)

# Tags scoring below this are not worth persisting even for retuning.
SCORE_FLOOR = 0.05

# Danbooru character tags look like ``name_(series)``. These qualifiers describe a
# variant of the character rather than the work it comes from.
NOT_A_SERIES = frozenset(
    {
        "cosplay",
        "young",
        "younger",
        "old",
        "older",
        "adult",
        "child",
        "loli",
        "shota",
        "male",
        "female",
        "human",
        "cat",
        "dog",
        "fox",
        "wolf",
        "bunny",
        "rabbit",
        "dragon",
        "swimsuit",
        "alternate",
        "original",
        "append",
        "cosplay_costume",
        "mother",
        "father",
        "real_life",
        "artist",
        "aged_up",
        "aged_down",
        "genderswap",
        "mecha",
        "robot",
    }
)
_SERIES_SUFFIX = re.compile(r"^(?P<name>.+?)_\((?P<series>[^()]+)\)$")


@dataclass(frozen=True)
class Thresholds:
    general: float
    character: float

    @property
    def as_dict(self) -> dict[str, float]:
        return {"general": self.general, "character": self.character}


def canonical_name(name: str) -> str:
    """Danbooru-style canonical spelling: trimmed, lower-case, spaces -> underscores."""
    return "_".join(str(name).strip().lower().split())


def series_from_character(name: str) -> str | None:
    """``rem_(re:zero)`` -> ``re:zero``; None when the qualifier is not a work."""
    match = _SERIES_SUFFIX.match(name)
    if not match:
        return None
    series = match.group("series").strip()
    if not series or series in NOT_A_SERIES or series.isdigit():
        return None
    return series


def effective_thresholds(session: Session | None = None) -> Thresholds:
    """Env defaults, overridden by anything saved on the settings page."""
    general, character = settings.general_threshold, settings.character_threshold
    if session is not None:
        from app.models import SettingKV

        for key, value in session.execute(
            select(SettingKV.key, SettingKV.value).where(
                SettingKV.key.in_(("general_threshold", "character_threshold"))
            )
        ).all():
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                continue
            if key == "general_threshold":
                general = parsed
            else:
                character = parsed
    return Thresholds(general=general, character=character)


def _follow_merges(session: Session, tag: Tag) -> Tag:
    seen: set[int] = set()
    while tag.merged_into_id and tag.id not in seen:
        seen.add(tag.id)
        nxt = session.get(Tag, tag.merged_into_id)
        if nxt is None:
            break
        tag = nxt
    return tag


def get_tag(session: Session, name: str, category: TagCategory, *, canonical: bool = True) -> Tag:
    """Fetch or create a tag, memoised per session (inference hits the same names constantly).

    Merged tags redirect to their survivor, so a WD14 re-run never resurrects a tag the
    user merged away. New character tags get their ``(series)`` parsed into a series tag.
    """
    raw = str(name).strip()
    name = canonical_name(raw) if canonical else raw
    if not name:
        raise ValueError("tag name is empty")
    cache: dict[tuple[str, TagCategory], int] = session.info.setdefault("tag_cache", {})
    key = (name, category)
    cached = cache.get(key)
    if cached is not None:
        tag = session.get(Tag, cached)
        if tag is not None:
            return tag

    lookup = select(Tag).where(Tag.name == name, Tag.category == category)
    tag = session.execute(lookup).scalar_one_or_none()
    if tag is None:
        # Several worker threads meet the same new WD14 tag at once: insert-or-ignore on
        # the (name, category) unique key instead of a racy select-then-insert.
        display = (
            raw
            if canonical and raw != name and raw.replace("_", " ") != name.replace("_", " ")
            else None  # keep the user's capitalisation for display
        )
        created = insert_ignore(
            session,
            Tag,
            [{"name": name, "category": category, "display_name": display}],
            ["name", "category"],
        )
        tag = session.execute(lookup).scalar_one()
        if created and category == TagCategory.character and tag.series_tag_id is None:
            series = series_from_character(name)
            if series:
                tag.series_tag_id = get_tag(session, series, TagCategory.series).id
    tag = _follow_merges(session, tag)
    cache[key] = tag.id
    return tag


def get_tag_by_name(session: Session, name: str) -> Tag | None:
    """Any-category lookup used by importers; prefers the most specific category.

    Falls back to the alias table so an importer can resolve "miku" to "hatsune_miku".
    """
    name = canonical_name(name)
    specificity = case(
        (Tag.category == TagCategory.character, 0),
        (Tag.category == TagCategory.series, 1),
        (Tag.category == TagCategory.artist, 2),
        else_=3,
    )
    tag = session.execute(
        select(Tag).where(Tag.name == name).order_by(specificity, Tag.id).limit(1)
    ).scalar_one_or_none()
    if tag is None:
        tag = session.execute(
            select(Tag)
            .join(TagAlias, TagAlias.tag_id == Tag.id)
            .where(func.lower(TagAlias.alias) == name)
            .order_by(specificity, Tag.id)
            .limit(1)
        ).scalar_one_or_none()
    return _follow_merges(session, tag) if tag is not None else None


def add_alias(session: Session, tag: Tag, alias: str) -> bool:
    alias = alias.strip()
    if not alias or canonical_name(alias) == tag.name:
        return False
    exists = session.execute(
        select(TagAlias.id).where(func.lower(TagAlias.alias) == alias.lower())
    ).first()
    if exists:
        return False
    session.add(TagAlias(tag_id=tag.id, alias=alias))
    return True


# --------------------------------------------------------------------------- counts


def insert_ignore(session: Session, model, rows: list[dict], conflict_cols: list[str]) -> int:
    """INSERT ... ON CONFLICT DO NOTHING; returns how many rows were actually inserted."""
    if not rows:
        return 0
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    else:  # pragma: no cover - other databases are not supported
        session.execute(insert(model), rows)
        return len(rows)
    stmt = dialect_insert(model).values(rows).on_conflict_do_nothing(index_elements=conflict_cols)
    return int(session.execute(stmt).rowcount or 0)


_PENDING_COUNTS = "pending_tag_counts"


def bump_counts(
    session: Session,
    tag_ids: Iterable[int],
    delta: int,
    *,
    status: TagStatus = TagStatus.confirmed,
) -> None:
    """Queue a count change. ``total`` counts visible (confirmed + suggested) links.

    Changes are collected per transaction and written once, in tag-id order, right before
    commit (:func:`flush_counts`). Popular tags such as ``1girl`` are touched by every
    tagging batch; updating them as they come made concurrent workers lock the same rows
    in different orders and deadlock on PostgreSQL.
    """
    if status == TagStatus.rejected:
        return
    pending: dict[tuple[int, bool], int] = session.info.setdefault(_PENDING_COUNTS, {})
    confirmed = status == TagStatus.confirmed
    for tag_id in tag_ids:
        key = (int(tag_id), confirmed)
        pending[key] = pending.get(key, 0) + delta


def flush_counts(session: Session) -> None:
    """Apply queued count changes: one locked, sorted pass (called before every commit)."""
    pending: dict[tuple[int, bool], int] | None = session.info.pop(_PENDING_COUNTS, None)
    if not pending:
        return
    per_tag: dict[int, list[int]] = {}
    for (tag_id, confirmed), d in pending.items():
        bucket = per_tag.setdefault(tag_id, [0, 0])
        bucket[0 if confirmed else 1] += d
    ids = sorted(t for t, (c, s) in per_tag.items() if c or s)
    if not ids:
        return
    insert_ignore(
        session,
        TagCount,
        [{"tag_id": t, "total": 0, "confirmed": 0, "suggested": 0} for t in ids],
        ["tag_id"],
    )
    if session.get_bind().dialect.name == "postgresql":
        session.execute(
            select(TagCount.tag_id)
            .where(TagCount.tag_id.in_(ids))
            .order_by(TagCount.tag_id)
            .with_for_update()
        ).all()
    by_delta: dict[tuple[int, int], list[int]] = {}
    for tag_id in ids:
        c, s = per_tag[tag_id]
        by_delta.setdefault((c, s), []).append(tag_id)
    for (c, s), group in by_delta.items():
        session.execute(
            update(TagCount)
            .where(TagCount.tag_id.in_(group))
            .values(
                {
                    TagCount.total: TagCount.total + c + s,
                    TagCount.confirmed: TagCount.confirmed + c,
                    TagCount.suggested: TagCount.suggested + s,
                }
            )
        )


@event.listens_for(SessionLocal, "before_commit")
def _counts_before_commit(session: Session) -> None:
    flush_counts(session)


@event.listens_for(SessionLocal, "after_rollback")
def _counts_after_rollback(session: Session) -> None:
    session.info.pop(_PENDING_COUNTS, None)


def refresh_tag_counts(session: Session, tag_ids: Iterable[int] | None = None) -> int:
    """Recompute counts from image_tags. `tag_ids=None` repairs the whole table."""
    ids = [int(t) for t in tag_ids] if tag_ids is not None else None
    flush_counts(session)

    reset = update(TagCount).values(total=0, confirmed=0, suggested=0)
    if ids is not None:
        reset = reset.where(TagCount.tag_id.in_(ids))
    session.execute(reset)

    stmt = (
        select(ImageTag.tag_id, func.count(), ImageTag.status)
        .where(ImageTag.status != TagStatus.rejected)
        .group_by(ImageTag.tag_id, ImageTag.status)
    )
    if ids is not None:
        stmt = stmt.where(ImageTag.tag_id.in_(ids))

    totals: dict[int, dict[str, int]] = {}
    for tag_id, n, status in session.execute(stmt).all():
        bucket = totals.setdefault(int(tag_id), {"total": 0, "confirmed": 0, "suggested": 0})
        bucket["total"] += n
        if status == TagStatus.confirmed:
            bucket["confirmed"] += n
        elif status == TagStatus.suggested:
            bucket["suggested"] += n

    known = set(session.execute(select(TagCount.tag_id)).scalars())
    for tag_id, bucket in totals.items():
        if tag_id in known:
            session.execute(update(TagCount).where(TagCount.tag_id == tag_id).values(**bucket))
        else:
            session.add(TagCount(tag_id=tag_id, **bucket))
    session.flush()
    return len(totals)


# --------------------------------------------------------------------------- scores / WD14


def store_scores(session: Session, image: Image, pred, model: str) -> None:
    """Persist raw scores (capped) so thresholds can be retuned without re-inference."""

    def cap(d: dict[str, float]) -> dict[str, float]:
        items = [(k, round(float(v), 4)) for k, v in d.items() if v >= SCORE_FLOOR]
        items.sort(key=lambda kv: kv[1], reverse=True)
        return dict(items[: settings.score_store_limit])

    row = session.get(ImageScore, image.id)
    if row is None:
        row = ImageScore(image_id=image.id)
        session.add(row)
    row.model = model
    row.general = cap(pred.general)
    row.character = cap(pred.characters)
    row.rating = {k: round(float(v), 4) for k, v in pred.rating.items()}


def _clear_source(session: Session, image_id: int, source: TagSource) -> None:
    """Drop visible tags from one source; rejected rows stay as tombstones."""
    rows = session.execute(
        select(ImageTag.tag_id, ImageTag.status).where(
            ImageTag.image_id == image_id,
            ImageTag.source == source,
            ImageTag.status != TagStatus.rejected,
        )
    ).all()
    if not rows:
        return
    session.execute(
        delete(ImageTag).where(
            ImageTag.image_id == image_id,
            ImageTag.source == source,
            ImageTag.status != TagStatus.rejected,
        )
    )
    for status in (TagStatus.confirmed, TagStatus.suggested):
        bump_counts(session, [t for t, s in rows if s == status], -1, status=status)


def clear_model_tags(session: Session, image_id: int) -> None:
    """Drop WD14-assigned tags before re-applying (manual, imported, rejected survive)."""
    _clear_source(session, image_id, TagSource.wd14)


def clear_imported_tags(session: Session, image_id: int) -> None:
    """Drop tags that came from metadata import, so re-importing is idempotent."""
    _clear_source(session, image_id, TagSource.import_)


def apply_tag_predictions(
    session: Session,
    image: Image,
    pred,
    *,
    source: TagSource = TagSource.wd14,
    thresholds: Thresholds | None = None,
) -> int:
    """Materialise image_tags from a TagPrediction at the given thresholds."""
    thr = thresholds or effective_thresholds(session)
    clear_model_tags(session, image.id)

    wanted: list[tuple[TagCategory, str, float]] = []
    wanted += [(TagCategory.general, n, s) for n, s in pred.general.items() if s >= thr.general]
    wanted += [
        (TagCategory.character, n, s) for n, s in pred.characters.items() if s >= thr.character
    ]
    if not wanted:
        session.flush()
        return 0

    # Anything already on the image - including a rejected tombstone - wins over the model.
    already = set(
        session.execute(select(ImageTag.tag_id).where(ImageTag.image_id == image.id)).scalars()
    )
    rows = []
    for category, name, score in wanted:
        # WD14 vocabulary is already canonical; keep it byte-for-byte (e.g. ":d", "^_^").
        tag = get_tag(session, name, category, canonical=False)
        if tag.id in already:
            continue
        already.add(tag.id)
        rows.append(
            {
                "image_id": image.id,
                "tag_id": tag.id,
                "source": source,
                "status": TagStatus.confirmed,
                "confidence": round(float(score), 4),
            }
        )
    added = _insert_links(session, rows)
    bump_counts(session, added, 1)
    session.flush()
    return len(added)


def _insert_links(session: Session, rows: list[dict]) -> list[int]:
    """Insert image_tags rows, skipping any another worker added meanwhile; returns tag ids."""
    if not rows:
        return []
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    else:
        from sqlalchemy.dialects.sqlite import insert as dialect_insert
    stmt = (
        dialect_insert(ImageTag)
        .values(rows)
        .on_conflict_do_nothing(index_elements=["image_id", "tag_id"])
        .returning(ImageTag.tag_id)
    )
    return [int(t) for t in session.execute(stmt).scalars()]


def rethreshold_image(session: Session, image: Image, thresholds: Thresholds) -> int:
    """Re-materialise WD14 tags from stored raw scores (no inference)."""
    row = session.get(ImageScore, image.id)
    if row is None:
        return 0

    class _Pred:
        general = row.general or {}
        characters = row.character or {}

    return apply_tag_predictions(session, image, _Pred(), thresholds=thresholds)


# --------------------------------------------------------------------------- human edits


def set_manual_tag(session: Session, image_id: int, tag: Tag) -> bool:
    """Add (or un-reject) a tag by hand. Returns True when something changed."""
    row = session.execute(
        select(ImageTag).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag.id)
    ).scalar_one_or_none()
    if row is None:
        session.add(
            ImageTag(
                image_id=image_id,
                tag_id=tag.id,
                source=TagSource.manual,
                status=TagStatus.confirmed,
                confidence=1.0,
            )
        )
        bump_counts(session, [tag.id], 1)
        return True
    if row.status == TagStatus.confirmed:
        return False
    if row.status == TagStatus.suggested:
        bump_counts(session, [tag.id], -1, status=TagStatus.suggested)
    row.status = TagStatus.confirmed
    row.source = TagSource.manual
    row.confidence = 1.0
    bump_counts(session, [tag.id], 1)
    return True


def set_manual_tag_bulk(session: Session, image_ids: Sequence[int], tag: Tag) -> int:
    """Apply one manual tag to many images in set-based queries. Returns changed count."""
    if not image_ids:
        return 0
    unique_ids = list(dict.fromkeys(int(i) for i in image_ids))
    changed = 0
    for start in range(0, len(unique_ids), 900):
        chunk = unique_ids[start : start + 900]
        existing = dict(
            session.execute(
                select(ImageTag.image_id, ImageTag.status).where(
                    ImageTag.tag_id == tag.id, ImageTag.image_id.in_(chunk)
                )
            ).all()
        )
        to_insert = [
            {
                "image_id": iid,
                "tag_id": tag.id,
                "source": TagSource.manual,
                "status": TagStatus.confirmed,
                "confidence": 1.0,
            }
            for iid in chunk
            if iid not in existing
        ]
        to_confirm = [iid for iid, st in existing.items() if st != TagStatus.confirmed]
        suggested_n = sum(1 for st in existing.values() if st == TagStatus.suggested)
        if to_confirm:
            session.execute(
                update(ImageTag)
                .where(ImageTag.tag_id == tag.id, ImageTag.image_id.in_(to_confirm))
                .values(status=TagStatus.confirmed, source=TagSource.manual, confidence=1.0)
                .execution_options(synchronize_session=False)
            )
        inserted = insert_ignore(session, ImageTag, to_insert, ["image_id", "tag_id"])
        if suggested_n:
            bump_counts(session, [tag.id], -suggested_n, status=TagStatus.suggested)
        delta = len(to_confirm) + inserted
        if delta:
            bump_counts(session, [tag.id], delta)
            changed += delta
    session.flush()
    return changed


def reject_tag(session: Session, image_id: int, tag_id: int) -> bool:
    """Remove a tag from an image *and remember that*, so nothing re-applies it.

    For a character tag the detections that carried it are detached too, so the overlay
    and the image tags agree; they go back to the pool for re-assignment, which skips this
    character for this image.
    """
    row = session.execute(
        select(ImageTag).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag_id)
    ).scalar_one_or_none()
    if row is None:
        tag = session.get(Tag, tag_id)
        if tag is None:
            return False
        session.add(
            ImageTag(
                image_id=image_id,
                tag_id=tag_id,
                source=TagSource.manual,
                status=TagStatus.rejected,
                confidence=0.0,
            )
        )
    elif row.status == TagStatus.rejected:
        return False
    else:
        bump_counts(session, [tag_id], -1, status=row.status)
        row.status = TagStatus.rejected
    session.execute(
        update(Detection)
        .where(
            Detection.image_id == image_id,
            Detection.character_tag_id == tag_id,
        )
        .values(
            character_tag_id=None,
            status=DetectionStatus.unassigned,
            cluster_id=None,
            confidence=0.0,
            is_master=False,
        )
    )
    session.flush()
    return True


def reject_tag_bulk(session: Session, image_ids: Sequence[int], tag: Tag) -> tuple[int, set[int]]:
    """Reject one tag across many images in set-based queries. Returns (changed, changed_ids)."""
    if not image_ids:
        return 0, set()
    unique_ids = list(dict.fromkeys(int(i) for i in image_ids))
    changed = 0
    changed_images: set[int] = set()
    for start in range(0, len(unique_ids), 900):
        chunk = unique_ids[start : start + 900]
        existing = dict(
            session.execute(
                select(ImageTag.image_id, ImageTag.status).where(
                    ImageTag.tag_id == tag.id, ImageTag.image_id.in_(chunk)
                )
            ).all()
        )
        to_insert = [
            {
                "image_id": iid,
                "tag_id": tag.id,
                "source": TagSource.manual,
                "status": TagStatus.rejected,
                "confidence": 0.0,
            }
            for iid in chunk
            if iid not in existing
        ]
        to_reject = [iid for iid, st in existing.items() if st != TagStatus.rejected]
        confirmed_n = sum(1 for st in existing.values() if st == TagStatus.confirmed)
        suggested_n = sum(1 for st in existing.values() if st == TagStatus.suggested)
        if to_reject:
            session.execute(
                update(ImageTag)
                .where(ImageTag.tag_id == tag.id, ImageTag.image_id.in_(to_reject))
                .values(status=TagStatus.rejected)
                .execution_options(synchronize_session=False)
            )
        inserted = insert_ignore(session, ImageTag, to_insert, ["image_id", "tag_id"])
        if confirmed_n:
            bump_counts(session, [tag.id], -confirmed_n, status=TagStatus.confirmed)
        if suggested_n:
            bump_counts(session, [tag.id], -suggested_n, status=TagStatus.suggested)
        affected = to_reject + [r["image_id"] for r in to_insert]
        if affected:
            session.execute(
                update(Detection)
                .where(Detection.image_id.in_(affected), Detection.character_tag_id == tag.id)
                .values(
                    character_tag_id=None,
                    status=DetectionStatus.unassigned,
                    cluster_id=None,
                    confidence=0.0,
                    is_master=False,
                )
                .execution_options(synchronize_session=False)
            )
        delta = len(to_reject) + inserted
        changed += delta
        if delta:
            changed_images.update(affected)
    session.flush()
    return changed, changed_images


def rejected_pairs(session: Session, image_ids: Iterable[int]) -> set[tuple[int, int]]:
    ids = list({int(i) for i in image_ids})
    if not ids:
        return set()
    out: set[tuple[int, int]] = set()
    for start in range(0, len(ids), 1000):
        chunk = ids[start : start + 1000]
        out.update(
            (int(a), int(b))
            for a, b in session.execute(
                select(ImageTag.image_id, ImageTag.tag_id).where(
                    ImageTag.image_id.in_(chunk), ImageTag.status == TagStatus.rejected
                )
            ).all()
        )
    return out


# --------------------------------------------------------------------------- characters


def sync_character_tags(session: Session, image_id: int) -> int:
    """Character tags on an image follow its detections (spec section 5).

    * a confirmed detection of X  -> X confirmed on the image
    * only suggested detections   -> X suggested (shown in review, not in search)
    * a tag the user rejected on this image is never re-added
    * tags from WD14 / import / manual edits are left alone
    Returns the number of links added.
    """
    rows = {
        int(tag_id): (source, status, confidence)
        for tag_id, source, status, confidence in session.execute(
            select(ImageTag.tag_id, ImageTag.source, ImageTag.status, ImageTag.confidence).where(
                ImageTag.image_id == image_id
            )
        ).all()
    }

    wanted: dict[int, tuple[TagStatus, TagSource, float]] = {}
    for tag_id, status, source, det_confidence in session.execute(
        select(
            Detection.character_tag_id,
            Detection.status,
            Detection.source,
            Detection.confidence,
        ).where(
            Detection.image_id == image_id,
            Detection.character_tag_id.is_not(None),
            Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]),
        )
    ).all():
        tag_status = (
            TagStatus.confirmed if status == DetectionStatus.confirmed else TagStatus.suggested
        )
        link_source = TagSource.knn if source == TagSource.knn else TagSource.cluster
        conf = (
            round(float(det_confidence), 4)
            if det_confidence is not None and det_confidence > 0
            else (1.0 if tag_status == TagStatus.confirmed else 0.5)
        )
        current = wanted.get(int(tag_id))
        if (
            current is None
            or (tag_status == TagStatus.confirmed and current[0] != TagStatus.confirmed)
            or (tag_status == current[0] and conf > current[2])
        ):
            wanted[int(tag_id)] = (tag_status, link_source, conf)

    derived = (TagSource.cluster, TagSource.knn)
    added = 0
    for tag_id, (status, source, conf) in wanted.items():
        existing = rows.get(tag_id)
        if existing is None:
            inserted = _insert_links(
                session,
                [
                    {
                        "image_id": image_id,
                        "tag_id": tag_id,
                        "source": source,
                        "status": status,
                        "confidence": conf,
                    }
                ],
            )
            bump_counts(session, inserted, 1, status=status)
            added += len(inserted)
        elif existing[1] == TagStatus.rejected:
            continue  # the human said "not on this image"
        elif existing[0] in derived and (existing[1] != status or existing[2] != conf):
            session.execute(
                update(ImageTag)
                .where(ImageTag.image_id == image_id, ImageTag.tag_id == tag_id)
                .values(status=status, source=source, confidence=conf)
            )
            if existing[1] != status:
                bump_counts(session, [tag_id], -1, status=existing[1])
                bump_counts(session, [tag_id], 1, status=status)

    stale = [
        tag_id
        for tag_id, (source, status, _conf) in rows.items()
        if source in derived and status != TagStatus.rejected and tag_id not in wanted
    ]
    if stale:
        session.execute(
            delete(ImageTag).where(
                ImageTag.image_id == image_id,
                ImageTag.tag_id.in_(stale),
                ImageTag.source.in_(derived),
                ImageTag.status != TagStatus.rejected,
            )
        )
        for tag_id in stale:
            bump_counts(session, [tag_id], -1, status=rows[tag_id][1])
    session.flush()
    return added

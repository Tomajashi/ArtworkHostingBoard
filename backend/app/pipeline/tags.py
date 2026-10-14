"""Tag rows, threshold application, and denormalised counts.

Raw WD14 scores are stored verbatim in `image_scores`; `image_tags` is the materialised
view at the *current* thresholds. That split is what lets thresholds be retuned without
re-running inference (see docs/adr/0001-store-raw-scores.md).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import case, delete, func, insert, select, update
from sqlalchemy.orm import Session

from ..enums import DetectionStatus, TagCategory, TagSource, TagStatus
from ..models import Detection, Image, ImageScore, ImageTag, Tag, TagAlias, TagCount
from ..settings import settings

log = logging.getLogger(__name__)

# Tags scoring below this are not worth persisting even for retuning.
SCORE_FLOOR = 0.05


@dataclass(frozen=True)
class Thresholds:
    general: float
    character: float

    @property
    def as_dict(self) -> dict[str, float]:
        return {"general": self.general, "character": self.character}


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


def get_tag(session: Session, name: str, category: TagCategory) -> Tag:
    """Fetch or create a tag, memoised per session (inference hits the same names constantly)."""
    name = name.strip()
    cache: dict[tuple[str, TagCategory], int] = session.info.setdefault("tag_cache", {})
    key = (name, category)
    cached = cache.get(key)
    if cached is not None:
        tag = session.get(Tag, cached)
        if tag is not None:
            return tag

    tag = session.execute(
        select(Tag).where(Tag.name == name, Tag.category == category)
    ).scalar_one_or_none()
    if tag is None:
        tag = Tag(name=name, category=category)
        session.add(tag)
        session.flush()
    cache[key] = tag.id
    return tag


def get_tag_by_name(session: Session, name: str) -> Tag | None:
    """Any-category lookup used by importers; prefers the most specific category.

    Falls back to the alias table so an importer can resolve "miku" to "hatsune_miku".
    """
    specificity = case(
        (Tag.category == TagCategory.character, 0),
        (Tag.category == TagCategory.series, 1),
        (Tag.category == TagCategory.artist, 2),
        else_=3,
    )
    tag = session.execute(
        select(Tag).where(Tag.name == name).order_by(specificity, Tag.id).limit(1)
    ).scalar_one_or_none()
    if tag is not None:
        return tag
    return session.execute(
        select(Tag)
        .join(TagAlias, TagAlias.tag_id == Tag.id)
        .where(TagAlias.alias == name)
        .order_by(specificity, Tag.id)
        .limit(1)
    ).scalar_one_or_none()


def add_alias(session: Session, tag: Tag, alias: str) -> bool:
    alias = alias.strip()
    if not alias or alias == tag.name:
        return False
    exists = session.execute(select(TagAlias.id).where(TagAlias.alias == alias)).first()
    if exists:
        return False
    session.add(TagAlias(tag_id=tag.id, alias=alias))
    return True


def bump_counts(session: Session, tag_ids: Iterable[int], delta: int) -> None:
    """Incremental count update for a handful of tags."""
    ids = {int(t) for t in tag_ids}
    if not ids:
        return
    # Count rows are created lazily: insert the missing ones before applying the delta.
    known = set(
        session.execute(select(TagCount.tag_id).where(TagCount.tag_id.in_(ids))).scalars().all()
    )
    missing = ids - known
    if missing:
        session.execute(
            insert(TagCount),
            [{"tag_id": tag_id, "total": 0, "confirmed": 0, "suggested": 0} for tag_id in missing],
        )
    session.execute(
        update(TagCount).where(TagCount.tag_id.in_(ids)).values(total=TagCount.total + delta)
    )


def refresh_tag_counts(session: Session, tag_ids: Iterable[int] | None = None) -> int:
    """Recompute counts from image_tags. `tag_ids=None` repairs the whole table."""
    ids = [int(t) for t in tag_ids] if tag_ids is not None else None

    reset = update(TagCount).values(total=0, confirmed=0, suggested=0)
    if ids is not None:
        reset = reset.where(TagCount.tag_id.in_(ids))
    session.execute(reset)

    stmt = select(ImageTag.tag_id, func.count(), ImageTag.status).group_by(
        ImageTag.tag_id, ImageTag.status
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


def store_scores(session: Session, image: Image, pred, model: str) -> None:
    """Persist raw scores (capped) so thresholds can be retuned without re-inference."""

    def cap(d: dict[str, float]) -> dict[str, float]:
        items = [(k, v) for k, v in d.items() if v >= SCORE_FLOOR]
        items.sort(key=lambda kv: kv[1], reverse=True)
        return dict(items[: settings.score_store_limit])

    row = session.get(ImageScore, image.id)
    if row is None:
        row = ImageScore(image_id=image.id)
        session.add(row)
    row.model = model
    row.general = cap(pred.general)
    row.character = cap(pred.characters)
    row.rating = dict(pred.rating)


def clear_model_tags(session: Session, image_id: int) -> None:
    """Drop WD14-assigned tags before re-applying (manual and imported tags survive)."""
    removed = (
        session.execute(
            select(ImageTag.tag_id).where(
                ImageTag.image_id == image_id,
                ImageTag.source == TagSource.wd14,
            )
        )
        .scalars()
        .all()
    )
    if removed:
        session.execute(
            delete(ImageTag).where(
                ImageTag.image_id == image_id,
                ImageTag.source == TagSource.wd14,
            )
        )
        bump_counts(session, removed, -1)


def clear_imported_tags(session: Session, image_id: int) -> None:
    """Drop tags that came from metadata import, so re-importing is idempotent."""
    removed = (
        session.execute(
            select(ImageTag.tag_id).where(
                ImageTag.image_id == image_id,
                ImageTag.source == TagSource.import_,
            )
        )
        .scalars()
        .all()
    )
    if removed:
        session.execute(
            delete(ImageTag).where(
                ImageTag.image_id == image_id,
                ImageTag.source == TagSource.import_,
            )
        )
        bump_counts(session, removed, -1)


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

    wanted: list[tuple[TagCategory, str, float, TagStatus]] = []
    wanted += [
        (TagCategory.general, n, s, TagStatus.confirmed)
        for n, s in pred.general.items()
        if s >= thr.general
    ]
    wanted += [
        (TagCategory.character, n, s, TagStatus.confirmed)
        for n, s in pred.characters.items()
        if s >= thr.character
    ]

    if not wanted:
        session.flush()
        return 0

    rows = []
    already = set(
        session.execute(select(ImageTag.tag_id).where(ImageTag.image_id == image.id)).scalars()
    )
    for category, name, score, status in wanted:
        tag = get_tag(session, name, category)
        if tag.id in already:
            continue  # a manual/imported tag for the same name wins; no unique-constraint clash
        already.add(tag.id)
        rows.append(
            {
                "image_id": image.id,
                "tag_id": tag.id,
                "source": source,
                "status": status,
                "confidence": round(float(score), 4),
            }
        )
    session.execute(insert(ImageTag).values(rows))
    bump_counts(session, [r["tag_id"] for r in rows], 1)
    session.flush()
    return len(rows)


def sync_character_tags(session: Session, image_id: int) -> int:
    """Character tags on an image follow its detections; manual tags are never removed."""
    current = dict(
        session.execute(
            select(ImageTag.tag_id, ImageTag.source).where(
                ImageTag.image_id == image_id,
                ImageTag.source.in_([TagSource.cluster, TagSource.knn, TagSource.manual]),
            )
        ).all()
    )

    detected = {
        int(tag_id)
        for tag_id in session.execute(
            select(Detection.character_tag_id).where(
                Detection.image_id == image_id,
                Detection.character_tag_id.is_not(None),
                Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]),
            )
        ).scalars()
        if tag_id is not None
    }

    stale = [
        tag_id
        for tag_id, src in current.items()
        if tag_id not in detected and src != TagSource.manual
    ]
    if stale:
        session.execute(
            delete(ImageTag).where(
                ImageTag.image_id == image_id,
                ImageTag.tag_id.in_(stale),
                ImageTag.source.in_([TagSource.cluster, TagSource.knn]),
            )
        )
        bump_counts(session, stale, -1)

    added = 0
    for tag_id in detected - set(current):
        session.execute(
            insert(ImageTag).values(
                image_id=image_id,
                tag_id=tag_id,
                source=TagSource.knn,
                status=TagStatus.confirmed,
                confidence=1.0,
            )
        )
        added += 1
    if added:
        bump_counts(session, detected - set(current), 1)
    session.flush()
    return added

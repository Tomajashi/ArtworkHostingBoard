"""Tag materialisation, counts and thresholds."""

from __future__ import annotations

import itertools

from sqlalchemy import select

from app.enums import TagCategory, TagSource, TagStatus
from app.ml.wd14 import TagPrediction
from app.models import Image, ImageScore, ImageTag, Tag, TagAlias, TagCount
from app.pipeline import tags as tag_ops
from app.settings import settings

_names = itertools.count()


def make_image(session) -> Image:
    digest = f"{next(_names):064x}"
    image = Image(
        sha256=digest,
        phash="0" * 16,
        phash_int=0,
        width=64,
        height=64,
        format="png",
        size_bytes=128,
    )
    session.add(image)
    session.flush()
    return image


def prediction() -> TagPrediction:
    return TagPrediction(
        general={"1girl": 0.95, "smile": 0.61, "looking_at_viewer": 0.2},
        characters={"hatsune_miku": 0.88, "misunderstood": 0.3},
        rating={"general": 0.9, "questionable": 0.08},
        model="wd-eva02-large-tagger-v3",
    )


def apply_predictions(session, image, general: float = 0.5, character: float = 0.5) -> int:
    return tag_ops.apply_tag_predictions(
        session, image, prediction(), thresholds=tag_ops.Thresholds(general, character)
    )


def link(session, image: Image, tag: Tag, source: TagSource, status: TagStatus) -> None:
    session.add(ImageTag(image_id=image.id, tag_id=tag.id, source=source, status=status))
    tag_ops.bump_counts(session, [tag.id], 1)


def counts_for(session) -> dict[str, int]:
    tag_ops.flush_counts(session)  # counts are written in one pass before commit
    return {
        tag.name: count.total
        for count, tag in session.query(TagCount, Tag).filter(TagCount.tag_id == Tag.id).all()
    }


def test_get_tag_is_memoised_and_category_scoped(session):
    a = tag_ops.get_tag(session, "1girl", TagCategory.general)
    b = tag_ops.get_tag(session, "1girl", TagCategory.general)
    c = tag_ops.get_tag(session, "1girl", TagCategory.character)
    assert a.id == b.id
    assert c.id != a.id
    assert session.query(Tag).count() == 2


def test_get_tag_strips_whitespace(session):
    tag = tag_ops.get_tag(session, "  long_hair  ", TagCategory.general)
    assert tag.name == "long_hair"


def test_apply_predictions_respects_thresholds(session):
    image = make_image(session)
    created = apply_predictions(session, image)
    session.flush()
    assert created == 3  # 1girl, smile, hatsune_miku

    rows = {
        tag.name: (row.status, row.source, row.confidence)
        for row, tag in session.query(ImageTag, Tag)
        .filter(ImageTag.tag_id == Tag.id, ImageTag.image_id == image.id)
        .all()
    }
    assert set(rows) == {"1girl", "smile", "hatsune_miku"}
    assert rows["1girl"] == (TagStatus.confirmed, TagSource.wd14, 0.95)
    assert rows["hatsune_miku"][0] == TagStatus.confirmed


def test_apply_predictions_bumps_counts(session):
    image = make_image(session)
    apply_predictions(session, image)
    session.flush()
    assert counts_for(session) == {"1girl": 1, "smile": 1, "hatsune_miku": 1}


def test_reapplying_replaces_model_tags_but_keeps_manual_ones(session):
    image = make_image(session)
    apply_predictions(session, image)
    manual = tag_ops.get_tag(session, "favourite", TagCategory.general)
    link(session, image, manual, TagSource.manual, TagStatus.confirmed)
    session.flush()

    # Second pass with a higher bar: the model tags shrink, the manual one survives.
    apply_predictions(session, image, general=0.9, character=0.9)
    session.flush()

    names = set(
        session.execute(
            select(Tag.name)
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(ImageTag.image_id == image.id)
        ).scalars()
    )
    assert names == {"1girl", "favourite"}

    counts = counts_for(session)
    assert counts.get("smile", 0) == 0  # net-zero changes write no row; missing = 0
    assert counts["1girl"] == 1
    assert counts["favourite"] == 1


def test_manual_tag_for_the_same_name_is_not_duplicated(session):
    image = make_image(session)
    existing = tag_ops.get_tag(session, "1girl", TagCategory.general)
    link(session, image, existing, TagSource.manual, TagStatus.confirmed)
    session.flush()

    apply_predictions(session, image)
    session.flush()

    same = session.query(ImageTag).filter(
        ImageTag.image_id == image.id, ImageTag.tag_id == existing.id
    )
    assert same.count() == 1


def test_refresh_tag_counts_recomputes_from_links(session):
    tag = tag_ops.get_tag(session, "ribbon", TagCategory.general)
    first, second = make_image(session), make_image(session)
    link(session, first, tag, TagSource.manual, TagStatus.confirmed)
    link(session, second, tag, TagSource.wd14, TagStatus.suggested)
    session.commit()

    # Deliberately wrong: refresh must rebuild it from the link table.
    stale = session.get(TagCount, tag.id)
    stale.total, stale.confirmed, stale.suggested = 99, 99, 0
    session.commit()

    assert tag_ops.refresh_tag_counts(session, [tag.id]) == 1
    session.commit()
    count = session.get(TagCount, tag.id)
    assert (count.total, count.confirmed, count.suggested) == (2, 1, 1)


def test_effective_thresholds_read_saved_values(session):
    from app.models import SettingKV

    default = tag_ops.effective_thresholds(session)
    session.add(SettingKV(key="general_threshold", value="0.8"))
    session.commit()

    updated = tag_ops.effective_thresholds(session)
    assert updated.general == 0.8
    assert updated.character == default.character


def test_store_scores_caps_and_sorts(session, monkeypatch):
    monkeypatch.setattr(settings, "score_store_limit", 2)
    image = make_image(session)
    tag_ops.store_scores(session, image, prediction(), model="wd-eva02-large-tagger-v3")
    session.commit()

    row = session.get(ImageScore, image.id)
    assert row is not None
    assert list(row.general) == ["1girl", "smile"]
    assert list(row.character) == ["hatsune_miku", "misunderstood"]
    assert row.model == "wd-eva02-large-tagger-v3"


def test_aliases_are_unique_and_never_self(session):
    tag = tag_ops.get_tag(session, "hatsune_miku", TagCategory.character)
    assert tag_ops.add_alias(session, tag, "miku") is True
    assert tag_ops.add_alias(session, tag, "miku") is False
    assert tag_ops.add_alias(session, tag, "hatsune_miku") is False
    assert tag_ops.add_alias(session, tag, "  ") is False
    session.commit()
    assert session.query(TagAlias).count() == 1

    resolved = tag_ops.get_tag_by_name(session, "miku")
    assert resolved is not None and resolved.id == tag.id


def test_counts_are_written_once_at_commit_and_dropped_on_rollback(session):
    """Concurrent workers deadlocked on tag_counts when every bump hit the rows directly."""
    tag = tag_ops.get_tag(session, "solo", TagCategory.general)
    tag_ops.bump_counts(session, [tag.id], 1)
    tag_ops.bump_counts(session, [tag.id], 1, status=TagStatus.suggested)
    assert session.get(TagCount, tag.id) is None  # nothing written yet
    session.commit()
    row = session.get(TagCount, tag.id)
    assert (row.total, row.confirmed, row.suggested) == (2, 1, 1)

    tag_ops.bump_counts(session, [tag.id], 5)
    session.rollback()
    session.commit()
    session.refresh(row)
    assert row.total == 2


def test_get_tag_tolerates_a_concurrent_insert(session):
    """Another worker created the same tag first: insert-or-ignore, then reuse it."""
    from app.db import SessionLocal

    with SessionLocal() as other:
        first = tag_ops.get_tag(other, "brand_new_tag", TagCategory.general)
        other.commit()
    again = tag_ops.get_tag(session, "brand_new_tag", TagCategory.general)
    assert again.id == first.id


def test_tag_merge_rejects_cycles_and_updates_series_pointers(client, session):
    s_old = tag_ops.get_tag(session, "old_series", TagCategory.series)
    s_new = tag_ops.get_tag(session, "new_series", TagCategory.series)
    char = Tag(name="heroine", category=TagCategory.character, series_tag_id=s_old.id)
    prev_merged = Tag(name="older_series", category=TagCategory.series, merged_into_id=s_old.id)
    session.add_all([char, prev_merged])
    session.commit()

    r = client.post("/api/tags/merge", json={"from_tag": s_old.id, "into_tag": s_new.id})
    assert r.status_code == 200
    session.expire_all()
    assert session.get(Tag, char.id).series_tag_id == s_new.id
    assert session.get(Tag, prev_merged.id).merged_into_id == s_new.id

    # Reversing or merging an already-merged tag must fail instead of creating a cycle.
    r_cycle = client.post("/api/tags/merge", json={"from_tag": s_new.id, "into_tag": s_old.id})
    assert r_cycle.status_code == 409
    r_dup = client.post("/api/tags/merge", json={"from_tag": s_old.id, "into_tag": s_new.id})
    assert r_dup.status_code == 409

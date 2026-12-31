"""Assign detections to named characters, weak labels, and threshold calibration.

Assignment is calibrated in *CCIP difference* space (lower = same character) with cosine
fallbacks for the degraded embedder:

* centroid match  - cheap, always available
* kNN vote        - median difference against a sample of the character's confirmed crops,
                    which survives outfit/style drift better than a single centroid

Above ``assign_confirm_*`` the detection is ``confirmed`` with source ``knn``; in the middle
band it becomes ``suggested`` and lands in the review queue; below it, it stays in the
unassigned pool for the next clustering pass. Every change is mirrored onto the image's
character tags.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, joinedload

from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource, TagStatus
from app.ml.embed import Embedder, cosine_distance
from app.models import Cluster, Detection, Image, ImageScore, ImageTag, Tag
from app.settings import settings

log = logging.getLogger(__name__)

_MAX_SAMPLES_PER_CHARACTER = 32


@dataclass
class AssignStats:
    considered: int = 0
    confirmed: int = 0
    suggested: int = 0
    unmatched: int = 0


@dataclass
class RecheckCharacterStats:
    considered: int = 0
    confirmed: int = 0
    suggested: int = 0
    removed: int = 0
    skipped_manual: int = 0


@dataclass
class CharacterSuggestionStats:
    considered: int = 0
    suggested: int = 0


@dataclass
class NamedCluster:
    cluster_id: int
    tag_id: int
    name: str
    centroid: np.ndarray
    samples: np.ndarray | None = None
    master_samples: np.ndarray | None = None
    sample_weights: np.ndarray | None = None


def has_named_characters(session: Session) -> bool:
    return (
        session.execute(
            select(Cluster.id)
            .where(Cluster.state == ClusterState.named, Cluster.centroid.isnot(None))
            .limit(1)
        ).first()
        is not None
    )


def named_clusters(session: Session, with_samples: bool = True) -> list[NamedCluster]:
    rows = session.execute(
        select(Cluster.id, Cluster.named_tag_id, Cluster.centroid, Tag.name)
        .join(Tag, Tag.id == Cluster.named_tag_id)
        .where(Cluster.state == ClusterState.named)
        .where(Cluster.named_tag_id.isnot(None))
        .where(Cluster.centroid.isnot(None))
    ).all()

    samples: dict[int, list[tuple[list[float], bool]]] = {}
    if with_samples and rows:
        # Master crops first, then newest confirmed crops of every named cluster in ONE query
        # (a per-cluster query was thousands of round trips, re-run for every page of assignments).
        ranked = (
            select(
                Detection.cluster_id.label("cluster_id"),
                Detection.embedding.label("embedding"),
                Detection.is_master.label("is_master"),
                func.row_number()
                .over(
                    partition_by=Detection.cluster_id,
                    order_by=(Detection.is_master.desc(), Detection.id.desc()),
                )
                .label("rank"),
            )
            .join(Cluster, Cluster.id == Detection.cluster_id)
            .where(
                Cluster.state == ClusterState.named,
                Detection.embedding.isnot(None),
                Detection.status == DetectionStatus.confirmed,
            )
            .subquery()
        )
        for cluster_id, embedding, is_master in session.execute(
            select(ranked.c.cluster_id, ranked.c.embedding, ranked.c.is_master)
            .where(ranked.c.rank <= _MAX_SAMPLES_PER_CHARACTER)
            .order_by(ranked.c.cluster_id, ranked.c.rank)
        ).all():
            samples.setdefault(int(cluster_id), []).append((embedding, bool(is_master)))

    master_w = max(1.0, float(settings.master_weight))
    out: list[NamedCluster] = []
    for cluster_id, tag_id, centroid, name in rows:
        entry = NamedCluster(
            cluster_id=cluster_id,
            tag_id=tag_id,
            name=name,
            centroid=np.asarray(centroid, dtype=np.float32),
        )
        pairs = samples.get(int(cluster_id), [])
        master_feats = [emb for emb, is_m in pairs if is_m]
        if master_feats:
            entry.master_samples = np.asarray(master_feats, dtype=np.float32)
        if len(pairs) >= 2 or master_feats:
            entry.samples = np.asarray([emb for emb, _m in pairs], dtype=np.float32)
            entry.sample_weights = np.asarray(
                [master_w if is_m else 1.0 for _emb, is_m in pairs], dtype=np.float32
            )
        out.append(entry)
    return out


def pair_difference(embedder: Embedder, a: np.ndarray, b: np.ndarray) -> float:
    """Authoritative "are these the same character?" score for two feature vectors."""
    pair = np.vstack([a.reshape(1, -1), b.reshape(1, -1)]).astype(np.float32)
    try:
        return float(embedder.differences(pair)[0, 1])
    except Exception:  # noqa: BLE001 - metric head unavailable, degrade to cosine
        return float(cosine_distance(pair)[0, 1])


def _thresholds(embedder: Embedder) -> tuple[float, float, bool]:
    """(confirm, suggest, use_difference) — difference thresholds are lower-is-better."""
    if getattr(embedder, "has_metric", True):
        # The defaults sit below CCIP's published same-character threshold (0.1785) on
        # purpose; `board calibrate` / the settings page tune them to the user's library.
        confirm = settings.assign_confirm_diff
        return confirm, max(settings.assign_suggest_diff, confirm), True
    return settings.assign_confirm_sim, settings.assign_suggest_sim, False


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of 1-D ``values`` with positive ``weights``."""
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_w = weights[order]
    cum_w = np.cumsum(sorted_w)
    cutoff = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, cutoff, side="left"))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def score_against(
    embedder: Embedder, feat: np.ndarray, target: NamedCluster, use_diff: bool
) -> tuple[float, float]:
    """Return (score, confidence) for one detection against one named cluster.

    Uses weighted kNN when the character has confirmed samples, giving master pictures
    higher weight (``settings.master_weight``); falls back to the centroid otherwise.
    """
    master_w = max(1.0, float(settings.master_weight))
    if use_diff:
        if target.samples is not None and len(target.samples) > 0:
            diffs = embedder.differences(np.vstack([feat.reshape(1, -1), target.samples]))[0, 1:]
            k = min(settings.knn_k, len(diffs))
            order = np.argsort(diffs)[:k]
            if target.sample_weights is not None:
                score = _weighted_median(diffs[order], target.sample_weights[order])
            else:
                score = float(np.median(diffs[order]))
            if target.master_samples is not None and len(target.master_samples) > 0:
                master_diffs = diffs[: len(target.master_samples)]
                master_k = min(max(1, settings.knn_k // 2), len(master_diffs))
                master_score = float(np.median(np.sort(master_diffs)[:master_k]))
                score = (master_w * master_score + score) / (master_w + 1.0)
        else:
            score = pair_difference(embedder, feat, target.centroid)
        return score, float(max(0.0, 1.0 - score))

    sim = float(
        np.dot(feat, target.centroid)
        / (np.linalg.norm(feat) * np.linalg.norm(target.centroid) + 1e-9)
    )
    if target.samples is not None and len(target.samples) > 0:
        sims = (
            target.samples
            @ feat
            / (np.linalg.norm(target.samples, axis=1) * np.linalg.norm(feat) + 1e-9)
        )
        k = min(settings.knn_k, len(sims))
        order = np.argsort(sims)[::-1][:k]
        if target.sample_weights is not None:
            knn_sim = _weighted_median(sims[order], target.sample_weights[order])
        else:
            knn_sim = float(np.median(sims[order]))
        if target.master_samples is not None and len(target.master_samples) > 0:
            master_sims = sims[: len(target.master_samples)]
            master_k = min(max(1, settings.knn_k // 2), len(master_sims))
            master_score = float(np.median(np.sort(master_sims)[::-1][:master_k]))
            sim = (master_w * master_score + knn_sim) / (master_w + 1.0)
        else:
            sim = max(sim, knn_sim)
    return sim, sim


def assign_pending(
    session: Session,
    embedder: Embedder,
    *,
    limit: int | None = None,
    after_id: int = 0,
    targets: list[NamedCluster] | None = None,
) -> tuple[AssignStats, int]:
    """Incrementally assign unassigned/suggested detections to named characters.

    Processes one page of detections with ``id > after_id`` and returns the stats plus the
    last id seen, so callers can page through the whole pool without revisiting rows.
    Pass ``targets`` (from :func:`named_clusters`) to reuse them across pages.
    """
    from app.ml.cluster import recompute_centroid
    from app.pipeline.tags import rejected_pairs, sync_character_tags

    stats = AssignStats()
    if targets is None:
        targets = named_clusters(session)
    if not targets:
        return stats, after_id

    confirm, suggest, use_diff = _thresholds(embedder)

    rows = session.execute(
        select(
            Detection.id,
            Detection.embedding,
            Detection.cluster_id,
            Detection.image_id,
            Detection.weak_label,
            Detection.status,
        )
        .where(Detection.id > after_id)
        .where(Detection.embedding.isnot(None))
        .where(Detection.status.in_([DetectionStatus.unassigned, DetectionStatus.suggested]))
        .order_by(Detection.id)
        .limit(limit or 500)
    ).all()
    stats.considered = len(rows)
    if not rows:
        return stats, after_id
    last_id = int(rows[-1][0])

    feats = np.asarray([r[1] for r in rows], dtype=np.float32)
    target_feats = np.asarray([t.centroid for t in targets], dtype=np.float32)
    norm_t = target_feats / (np.linalg.norm(target_feats, axis=1, keepdims=True) + 1e-9)
    norm_f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    cos_dist = 1.0 - (norm_t @ norm_f.T)  # (C, B), lower is better

    if use_diff:
        if len(targets) <= 64:
            matrix = embedder.differences(np.vstack([target_feats, feats]))[
                : len(targets), len(targets) :
            ]
        else:
            # Pre-filter top-M cosine candidates per detection so CCIP metric-head cost stays
            # bounded even with thousands of named characters.
            top_m = min(16, len(targets))
            top_idx = np.argpartition(cos_dist, top_m - 1, axis=0)[:top_m, :]
            unique_cands = np.unique(top_idx)
            matrix = np.full((len(targets), len(rows)), np.inf, dtype=np.float32)
            if len(unique_cands) <= 256:
                sub = embedder.differences(np.vstack([target_feats[unique_cands], feats]))[
                    : len(unique_cands), len(unique_cands) :
                ]
                matrix[unique_cands, :] = sub
            else:
                for i in range(len(rows)):
                    cands = top_idx[:, i]
                    sub = embedder.differences(np.vstack([target_feats[cands], feats[i : i + 1]]))[
                        : len(cands), len(cands)
                    ]
                    matrix[cands, i] = sub
    else:
        matrix = cos_dist

    rejected = rejected_pairs(session, [r[3] for r in rows])
    touched_images: set[int] = set()
    touched_clusters: set[int] = set()

    for i, (det_id, _emb, cluster_id, image_id, weak_label, status) in enumerate(rows):
        order = np.argsort(matrix[:, i])
        best = next(
            (int(j) for j in order if (int(image_id), targets[int(j)].tag_id) not in rejected),
            None,
        )
        if best is None:
            stats.unmatched += 1
            continue
        target = targets[best]
        score = float(matrix[best, i])

        # kNN refinement for the single best candidate only (keeps cost linear). `score` is
        # a distance in both modes here; score_against returns a similarity for cosine.
        # When the character has master pictures, their weighted reference governs the score.
        if target.samples is not None:
            refined, _conf = score_against(embedder, feats[i], target, use_diff)
            refined_dist = refined if use_diff else 1.0 - refined
            score = refined_dist if target.master_samples is not None else min(score, refined_dist)
        confidence = max(0.0, 1.0 - score)

        if use_diff:
            is_confirmed = score <= confirm
            is_suggested = score <= suggest
            # A confident WD14 weak label for the same name is extra evidence, enough to
            # put a borderline match in front of a human - never enough to auto-confirm.
            if not is_suggested and weak_label and weak_label == target.name:
                is_suggested = score <= suggest * 1.25
        else:
            similarity = 1.0 - score
            is_confirmed = similarity >= confirm
            is_suggested = similarity >= suggest
            if not is_suggested and weak_label and weak_label == target.name:
                is_suggested = similarity >= suggest * 0.8

        if not is_suggested:
            stats.unmatched += 1
            if status == DetectionStatus.suggested:
                # thresholds were tightened: the old suggestion no longer stands
                session.execute(
                    update(Detection)
                    .where(Detection.id == det_id)
                    .values(
                        status=DetectionStatus.unassigned,
                        character_tag_id=None,
                        cluster_id=None,
                        confidence=0.0,
                    )
                )
                touched_images.add(int(image_id))
                if cluster_id:
                    touched_clusters.add(int(cluster_id))
            continue

        session.execute(
            update(Detection)
            .where(Detection.id == det_id)
            .values(
                cluster_id=target.cluster_id,
                character_tag_id=target.tag_id,
                status=DetectionStatus.confirmed if is_confirmed else DetectionStatus.suggested,
                source=TagSource.knn,
                confidence=round(min(max(confidence, 0.0), 1.0), 4),
            )
        )
        touched_images.add(int(image_id))
        if cluster_id and cluster_id != target.cluster_id:
            touched_clusters.add(int(cluster_id))
        touched_clusters.add(target.cluster_id)
        if is_confirmed:
            stats.confirmed += 1
        else:
            stats.suggested += 1

    for image_id in touched_images:
        sync_character_tags(session, image_id)
    for cid in touched_clusters:
        recompute_centroid(session, cid, commit=False)
    session.commit()
    log.info(
        "Assign: %d considered -> %d confirmed, %d suggested, %d unmatched",
        stats.considered,
        stats.confirmed,
        stats.suggested,
        stats.unmatched,
    )
    return stats, last_id


def recheck_character(
    session: Session,
    embedder: Embedder,
    tag_id: int,
    *,
    job=None,
) -> RecheckCharacterStats:
    """Re-evaluate all non-manual images/detections of one character against its current clusters.

    Called after applying or changing master pictures so the character's images are re-run
    to verify whether they still apply. Master detections and manually verified tags/crops
    are never downgraded or removed.
    """
    from app.ml.cluster import recompute_centroid
    from app.pipeline import queue
    from app.pipeline.tags import bump_counts, sync_character_tags

    stats = RecheckCharacterStats()
    cluster_ids = list(
        session.execute(
            select(Cluster.id).where(
                Cluster.named_tag_id == tag_id, Cluster.state == ClusterState.named
            )
        ).scalars()
    )
    for cid in cluster_ids:
        recompute_centroid(session, int(cid), commit=False)
    session.flush()

    targets = [t for t in named_clusters(session) if t.tag_id == tag_id]
    if not targets:
        return stats

    confirm, suggest, use_diff = _thresholds(embedder)

    tag_image_ids = set(
        session.execute(
            select(ImageTag.image_id)
            .join(Image, Image.id == ImageTag.image_id)
            .where(
                ImageTag.tag_id == tag_id,
                ImageTag.status.in_([TagStatus.confirmed, TagStatus.suggested]),
                Image.trashed_at.is_(None),
            )
        ).scalars()
    )
    det_image_ids = set(
        session.execute(
            select(Detection.image_id)
            .join(Image, Image.id == Detection.image_id)
            .where(
                Detection.character_tag_id == tag_id,
                Detection.status.in_([DetectionStatus.confirmed, DetectionStatus.suggested]),
                Image.trashed_at.is_(None),
            )
        ).scalars()
    )
    image_ids = sorted(tag_image_ids | det_image_ids)
    total = len(image_ids)
    if not total:
        return stats

    touched_clusters: set[int] = set()
    for idx, image_id in enumerate(image_ids, start=1):
        img_tag = session.execute(
            select(ImageTag).where(ImageTag.image_id == image_id, ImageTag.tag_id == tag_id)
        ).scalar_one_or_none()
        dets = (
            session.execute(
                select(Detection).where(
                    Detection.image_id == image_id,
                    Detection.embedding.isnot(None),
                    Detection.status.notin_([DetectionStatus.rejected, DetectionStatus.ignored]),
                )
            )
            .scalars()
            .all()
        )
        if not dets:
            continue

        is_manual_tag = (
            img_tag is not None
            and img_tag.source == TagSource.manual
            and img_tag.status == TagStatus.confirmed
        )
        has_protected_det = any(
            d.character_tag_id == tag_id
            and (
                d.is_master
                or (d.status == DetectionStatus.confirmed and d.source == TagSource.manual)
            )
            for d in dets
        )
        if is_manual_tag or has_protected_det:
            stats.skipped_manual += 1
            if job is not None and (idx % 50 == 0 or idx == total):
                queue.set_progress(session, job, idx, total)
            continue

        stats.considered += 1
        any_confirmed = False
        any_suggested = False
        det_removed_on_image = False

        for d in dets:
            # Never touch detections already confirmed for a different character.
            if d.character_tag_id not in (None, tag_id) and d.status == DetectionStatus.confirmed:
                continue
            feat = np.asarray(d.embedding, dtype=np.float32)
            best_target: NamedCluster | None = None
            best_score: float | None = None
            best_conf = 0.0
            for t in targets:
                sc, conf = score_against(embedder, feat, t, use_diff)
                if best_score is None or (sc < best_score if use_diff else sc > best_score):
                    best_score = sc
                    best_conf = conf
                    best_target = t
            if best_target is None or best_score is None:
                continue

            if use_diff:
                is_confirmed = best_score <= confirm
                is_suggested = best_score <= suggest
                if not is_suggested and d.weak_label and d.weak_label == best_target.name:
                    is_suggested = best_score <= suggest * 1.25
            else:
                is_confirmed = best_score >= confirm
                is_suggested = best_score >= suggest
                if not is_suggested and d.weak_label and d.weak_label == best_target.name:
                    is_suggested = best_score >= suggest * 0.8

            old_cluster = d.cluster_id
            if is_confirmed:
                d.cluster_id = best_target.cluster_id
                d.character_tag_id = tag_id
                d.status = DetectionStatus.confirmed
                d.source = TagSource.knn
                d.confidence = round(min(max(best_conf, 0.0), 1.0), 4)
                any_confirmed = True
                stats.confirmed += 1
                if old_cluster and old_cluster != best_target.cluster_id:
                    touched_clusters.add(int(old_cluster))
                touched_clusters.add(best_target.cluster_id)
            elif is_suggested:
                d.cluster_id = best_target.cluster_id
                d.character_tag_id = tag_id
                d.status = DetectionStatus.suggested
                d.source = TagSource.knn
                d.confidence = round(min(max(best_conf, 0.0), 1.0), 4)
                any_suggested = True
                stats.suggested += 1
                if old_cluster and old_cluster != best_target.cluster_id:
                    touched_clusters.add(int(old_cluster))
                touched_clusters.add(best_target.cluster_id)
            elif d.character_tag_id == tag_id:
                d.cluster_id = None
                d.character_tag_id = None
                d.status = DetectionStatus.unassigned
                d.confidence = 0.0
                det_removed_on_image = True
                stats.removed += 1
                if old_cluster:
                    touched_clusters.add(int(old_cluster))

        session.flush()
        sync_character_tags(session, image_id)

        # Also reconcile non-derived, non-manual tags (e.g. WD14 / import) on images whose
        # embedded people were all evaluated and did not confirm this character.
        if (
            img_tag is not None
            and img_tag.source not in (TagSource.manual, TagSource.knn, TagSource.cluster)
            and img_tag.status != TagStatus.rejected
        ):
            if any_confirmed:
                pass
            elif any_suggested:
                if img_tag.status == TagStatus.confirmed:
                    img_tag.status = TagStatus.suggested
                    bump_counts(session, [tag_id], -1, status=TagStatus.confirmed)
                    bump_counts(session, [tag_id], 1, status=TagStatus.suggested)
            else:
                prev_status = img_tag.status
                session.execute(delete(ImageTag).where(ImageTag.id == img_tag.id))
                bump_counts(session, [tag_id], -1, status=prev_status)
                if not det_removed_on_image:
                    stats.removed += 1

        if idx % 50 == 0 or idx == total:
            if job is not None:
                queue.set_progress(session, job, idx, total)
            session.commit()

    for cid in sorted(touched_clusters):
        recompute_centroid(session, cid, commit=False)
    session.commit()
    log.info(
        "Recheck character %d: %d considered -> %d confirmed, %d suggested, "
        "%d removed, %d manual skipped",
        tag_id,
        stats.considered,
        stats.confirmed,
        stats.suggested,
        stats.removed,
        stats.skipped_manual,
    )
    return stats


def find_character_suggestions(
    session: Session,
    embedder: Embedder,
    tag_id: int,
    *,
    batch_size: int = 500,
    job=None,
) -> CharacterSuggestionStats:
    """Search unverified detections across the library for possible matches of one character.

    Skips images that already have ``tag_id`` confirmed or rejected, skips any detection
    that is confirmed/rejected/ignored, and skips images whose people are all already
    manually verified. Matching detections are marked ``suggested`` so they appear in the
    character's Suggestions tab.
    """
    from app.pipeline import queue
    from app.pipeline.tags import rejected_pairs, sync_character_tags

    stats = CharacterSuggestionStats()
    targets = [t for t in named_clusters(session) if t.tag_id == tag_id]
    if not targets:
        return stats

    _confirm, suggest, use_diff = _thresholds(embedder)
    target_feats = np.asarray([t.centroid for t in targets], dtype=np.float32)
    norm_t = target_feats / (np.linalg.norm(target_feats, axis=1, keepdims=True) + 1e-9)

    already_applied = (
        select(ImageTag.id)
        .where(
            ImageTag.image_id == Detection.image_id,
            ImageTag.tag_id == tag_id,
            ImageTag.status.in_([TagStatus.confirmed, TagStatus.rejected]),
        )
        .exists()
    )

    base_where = (
        Detection.embedding.isnot(None),
        Detection.status.in_([DetectionStatus.unassigned, DetectionStatus.suggested]),
        Image.trashed_at.is_(None),
        ~already_applied,
    )
    total = int(
        session.execute(
            select(func.count())
            .select_from(Detection)
            .join(Image, Image.id == Detection.image_id)
            .where(*base_where)
        ).scalar_one()
        or 0
    )
    if not total:
        return stats

    after_id = 0
    done = 0
    while True:
        rows = session.execute(
            select(
                Detection.id,
                Detection.embedding,
                Detection.image_id,
                Detection.weak_label,
                Detection.status,
                Detection.character_tag_id,
                Detection.confidence,
            )
            .join(Image, Image.id == Detection.image_id)
            .where(Detection.id > after_id, *base_where)
            .order_by(Detection.id)
            .limit(batch_size)
        ).all()
        if not rows:
            break
        after_id = int(rows[-1][0])
        stats.considered += len(rows)
        done += len(rows)

        batch_image_ids = list({int(r[2]) for r in rows})
        # Skip images that already have manually verified character tags covering all people.
        manual_counts = dict(
            session.execute(
                select(ImageTag.image_id, func.count())
                .join(Tag, Tag.id == ImageTag.tag_id)
                .where(
                    ImageTag.image_id.in_(batch_image_ids),
                    Tag.category == TagCategory.character,
                    ImageTag.source == TagSource.manual,
                    ImageTag.status == TagStatus.confirmed,
                )
                .group_by(ImageTag.image_id)
            ).all()
        )
        skip_images: set[int] = set()
        if manual_counts:
            live_counts = dict(
                session.execute(
                    select(Detection.image_id, func.count())
                    .where(
                        Detection.image_id.in_(list(manual_counts)),
                        Detection.status.notin_(
                            [DetectionStatus.rejected, DetectionStatus.ignored]
                        ),
                    )
                    .group_by(Detection.image_id)
                ).all()
            )
            for iid, m_cnt in manual_counts.items():
                if int(m_cnt or 0) >= int(live_counts.get(iid, 0) or 0):
                    skip_images.add(int(iid))

        rejected = rejected_pairs(session, batch_image_ids)
        feats = np.asarray([r[1] for r in rows], dtype=np.float32)
        norm_f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        cos_dist = 1.0 - (norm_t @ norm_f.T)  # (C, B)

        if use_diff:
            matrix = embedder.differences(np.vstack([target_feats, feats]))[
                : len(targets), len(targets) :
            ]
        else:
            matrix = cos_dist

        touched_images: set[int] = set()
        for i, (det_id, _emb, image_id, weak_label, status, cur_tag_id, cur_conf) in enumerate(
            rows
        ):
            iid = int(image_id)
            if iid in skip_images or (iid, tag_id) in rejected:
                continue
            best_idx = int(np.argmin(matrix[:, i]))
            target = targets[best_idx]
            score = float(matrix[best_idx, i])

            if target.samples is not None:
                refined, _conf = score_against(embedder, feats[i], target, use_diff)
                refined_dist = refined if use_diff else 1.0 - refined
                score = (
                    refined_dist if target.master_samples is not None else min(score, refined_dist)
                )
            confidence = round(min(max(1.0 - score, 0.0), 1.0), 4)

            if use_diff:
                is_suggested = score <= suggest
                if not is_suggested and weak_label and weak_label == target.name:
                    is_suggested = score <= suggest * 1.25
            else:
                similarity = 1.0 - score
                is_suggested = similarity >= suggest
                if not is_suggested and weak_label and weak_label == target.name:
                    is_suggested = similarity >= suggest * 0.8

            if not is_suggested:
                continue
            # If already suggested for a different character with higher confidence, keep it.
            if (
                status == DetectionStatus.suggested
                and cur_tag_id not in (None, tag_id)
                and float(cur_conf or 0.0) >= confidence
            ):
                continue

            session.execute(
                update(Detection)
                .where(Detection.id == det_id)
                .values(
                    cluster_id=target.cluster_id,
                    character_tag_id=tag_id,
                    status=DetectionStatus.suggested,
                    source=TagSource.knn,
                    confidence=confidence,
                )
            )
            touched_images.add(iid)
            stats.suggested += 1

        for iid in touched_images:
            sync_character_tags(session, iid)
        if job is not None:
            queue.set_progress(session, job, min(done, total), total)
        session.commit()

    log.info(
        "Find suggestions for character %d: %d considered -> %d suggested",
        tag_id,
        stats.considered,
        stats.suggested,
    )
    return stats


# --------------------------------------------------------------------------- cluster naming


def apply_cluster_name(session: Session, cluster: Cluster, tag: Tag) -> int:
    """Name a cluster: every eligible member becomes a confirmed detection of ``tag``.

    Rejected and ignored crops stay as they are (the user split them out); the image tags
    of every member follow immediately. Returns how many detections were confirmed.
    """
    from app.ml.cluster import recompute_centroid
    from app.pipeline.tags import rejected_pairs, sync_character_tags

    cluster.named_tag_id = tag.id
    cluster.state = ClusterState.named
    members = session.execute(
        select(Detection.id, Detection.image_id).where(
            Detection.cluster_id == cluster.id,
            Detection.status.in_(
                [DetectionStatus.unassigned, DetectionStatus.suggested, DetectionStatus.confirmed]
            ),
        )
    ).all()
    rejected = rejected_pairs(session, [m[1] for m in members])
    eligible = [m[0] for m in members if (int(m[1]), tag.id) not in rejected]
    if eligible:
        session.execute(
            update(Detection)
            .where(Detection.id.in_(eligible))
            .where(Detection.status != DetectionStatus.confirmed)
            .values(
                status=DetectionStatus.confirmed,
                source=TagSource.cluster,
                confidence=1.0,
                character_tag_id=tag.id,
            )
        )
        # already-confirmed members follow the cluster's (possibly corrected) name
        session.execute(
            update(Detection).where(Detection.id.in_(eligible)).values(character_tag_id=tag.id)
        )
    session.flush()
    for image_id in {int(m[1]) for m in members}:
        sync_character_tags(session, image_id)
    recompute_centroid(session, cluster.id, commit=False)
    session.flush()
    return len(eligible)


# --------------------------------------------------------------------------- weak labels


def _solo_score(general: dict) -> float:
    return float(general.get("solo", 0.0))


def refresh_weak_label(session: Session, image_id: int) -> None:
    """Spec section 3: a detection gets a weak label only when the image is clearly solo.

    Exactly one live detection, WD14 says ``solo``, and its top character score reaches
    ``weak_label_min_sim`` (0.85). Otherwise any stale weak label is cleared.
    """
    detections = (
        session.execute(
            select(Detection).where(
                Detection.image_id == image_id,
                Detection.status.notin_([DetectionStatus.rejected, DetectionStatus.ignored]),
            )
        )
        .scalars()
        .all()
    )
    if not detections:
        return
    label: str | None = None
    scores = session.get(ImageScore, image_id)
    image = session.get(Image, image_id)
    # a video's character tags are merged over many frames: they do not name one crop
    is_video = image is not None and image.media_kind == "video"
    if len(detections) == 1 and scores is not None and not is_video:
        characters = scores.character or {}
        if characters and _solo_score(scores.general or {}) >= settings.general_threshold:
            name, score = max(characters.items(), key=lambda kv: kv[1])
            if score >= settings.weak_label_min_sim:
                label = name
    for d in detections:
        d.weak_label = label if len(detections) == 1 else None
    session.flush()


def apply_weak_labels(session: Session, *, batch: int = 2000) -> int:
    """Recompute weak labels for every image with detections (after retuning)."""
    updated = 0
    last = 0
    while True:
        ids = (
            session.execute(
                select(Detection.image_id)
                .where(Detection.image_id > last)
                .group_by(Detection.image_id)
                .order_by(Detection.image_id)
                .limit(batch)
            )
            .scalars()
            .all()
        )
        if not ids:
            break
        for image_id in ids:
            refresh_weak_label(session, int(image_id))
        updated += len(ids)
        last = int(ids[-1])
        session.commit()
    return updated


# --------------------------------------------------------------------------- review helpers


def review_queue(session: Session, *, limit: int = 100, offset: int = 0):
    """Suggested detections, most ambiguous first (the spec's "needs review" queue).

    Pictures in the NAS trash are left out until they are restored.
    """
    return (
        session.execute(
            select(Detection)
            .options(joinedload(Detection.cluster), joinedload(Detection.character_tag))
            .join(Image, Image.id == Detection.image_id)
            .where(Detection.status == DetectionStatus.suggested, Image.trashed_at.is_(None))
            .order_by(Detection.confidence.asc(), Detection.id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )


def bulk_accept(session: Session, *, min_confidence: float = 0.85) -> int:
    """Accept every suggestion at or above ``min_confidence`` (inbox bulk action)."""
    from app.pipeline.tags import sync_character_tags

    image_ids = (
        session.execute(
            select(Detection.image_id)
            .where(
                Detection.status == DetectionStatus.suggested,
                Detection.confidence >= min_confidence,
            )
            .distinct()
        )
        .scalars()
        .all()
    )
    result = session.execute(
        update(Detection)
        .where(Detection.status == DetectionStatus.suggested)
        .where(Detection.confidence >= min_confidence)
        .values(status=DetectionStatus.confirmed)
    )
    for image_id in image_ids:
        sync_character_tags(session, int(image_id))
    session.commit()
    return int(result.rowcount or 0)


def character_stats(session: Session) -> dict[str, int]:
    counts = dict(
        session.execute(select(Detection.status, func.count()).group_by(Detection.status)).all()
    )

    def get(status: DetectionStatus) -> int:
        return int(counts.get(status, 0) or counts.get(status.value, 0) or 0)

    characters = session.execute(
        select(func.count(func.distinct(Cluster.named_tag_id))).where(
            Cluster.state == ClusterState.named
        )
    ).scalar_one()
    return {
        "detections": int(sum(int(v) for v in counts.values())),
        "confirmed": get(DetectionStatus.confirmed),
        "suggested": get(DetectionStatus.suggested),
        "unassigned": get(DetectionStatus.unassigned),
        "characters": int(characters or 0),
    }


def spot_check(session: Session, tag_id: int, *, n: int = 24, seed: int | None = None) -> list:
    """Random sample of a character's confirmed detections, for precision checks."""
    ids = (
        session.execute(
            select(Detection.id).where(
                Detection.character_tag_id == tag_id,
                Detection.status == DetectionStatus.confirmed,
            )
        )
        .scalars()
        .all()
    )
    rng = random.Random(seed)
    chosen = rng.sample(list(ids), min(n, len(ids)))
    if not chosen:
        return []
    return (
        session.execute(select(Detection).where(Detection.id.in_(chosen)).order_by(Detection.id))
        .scalars()
        .all()
    )


# --------------------------------------------------------------------------- calibration


def calibrate_thresholds(
    session: Session, embedder: Embedder, *, max_per_character: int = 40, max_total: int = 2000
) -> dict:
    """Pick assignment thresholds from the user's own confirmed data (spec section 6).

    Pairs of confirmed crops of the same character give the "same" distribution; pairs
    across characters give "different". ``confirm`` is the loosest distance that keeps
    99 % precision, ``suggest`` the distance that catches 95 % of same-character pairs.
    """
    by_char: dict[int, list[list[float]]] = defaultdict(list)
    for tag_id, emb in session.execute(
        select(Detection.character_tag_id, Detection.embedding)
        .join(Tag, Tag.id == Detection.character_tag_id)
        .where(
            Detection.status == DetectionStatus.confirmed,
            Detection.embedding.isnot(None),
            Tag.category == TagCategory.character,
        )
        .order_by(func.random())
        .limit(max_total * 4)
    ).all():
        bucket = by_char[int(tag_id)]
        if len(bucket) < max_per_character:
            bucket.append(emb)
    usable = {k: v for k, v in by_char.items() if len(v) >= 2}
    if len(usable) < 2:
        return {
            "ok": False,
            "reason": "need at least two characters with two or more confirmed crops each",
            "characters": len(usable),
        }

    labels: list[int] = []
    feats: list[list[float]] = []
    for tag_id, rows in usable.items():
        for emb in rows:
            if len(feats) >= max_total:
                break
            labels.append(tag_id)
            feats.append(emb)
    arr = np.asarray(feats, dtype=np.float32)
    dist = embedder.differences(arr)
    lab = np.asarray(labels)
    iu = np.triu_indices(len(lab), k=1)
    pair_d = dist[iu]
    same = lab[iu[0]] == lab[iu[1]]
    same_d, diff_d = np.sort(pair_d[same]), np.sort(pair_d[~same])
    if not len(same_d) or not len(diff_d):
        return {"ok": False, "reason": "not enough pairs", "characters": len(usable)}

    use_diff = bool(getattr(embedder, "has_metric", True))
    candidates = np.unique(np.quantile(pair_d, np.linspace(0.001, 0.6, 400)))
    confirm = float(same_d[0])
    for t in candidates:
        tp = np.searchsorted(same_d, t, side="right")
        fp = np.searchsorted(diff_d, t, side="right")
        if tp and tp / (tp + fp) >= 0.99:
            confirm = float(t)
    suggest = float(np.quantile(same_d, 0.95))
    suggest = max(suggest, confirm)

    hist_edges = np.linspace(0, float(np.quantile(pair_d, 0.99)), 31)
    result = {
        "ok": True,
        "metric": "ccip_difference" if use_diff else "cosine_distance",
        "characters": len(usable),
        "detections": len(lab),
        "same_pairs": int(same.sum()),
        "different_pairs": int((~same).sum()),
        "confirm": round(confirm, 4),
        "suggest": round(suggest, 4),
        "precision_at_confirm": round(
            float(
                np.searchsorted(same_d, confirm, side="right")
                / max(
                    np.searchsorted(same_d, confirm, side="right")
                    + np.searchsorted(diff_d, confirm, side="right"),
                    1,
                )
            ),
            4,
        ),
        "recall_at_suggest": round(
            float(np.searchsorted(same_d, suggest, side="right") / len(same_d)), 4
        ),
        "histogram": {
            "edges": [round(float(e), 4) for e in hist_edges],
            "same": np.histogram(same_d, bins=hist_edges)[0].tolist(),
            "different": np.histogram(diff_d, bins=hist_edges)[0].tolist(),
        },
    }
    if not use_diff:
        # cosine settings are similarities (higher = same)
        result["confirm_setting"] = {"assign_confirm_sim": round(1 - confirm, 4)}
        result["suggest_setting"] = {"assign_suggest_sim": round(1 - suggest, 4)}
    else:
        result["confirm_setting"] = {"assign_confirm_diff": round(confirm, 4)}
        result["suggest_setting"] = {"assign_suggest_diff": round(suggest, 4)}
    return result


def image_ids_for_tag(session: Session, tag_id: int) -> list[int]:
    return [
        int(i)
        for i in session.execute(
            select(ImageTag.image_id).where(
                ImageTag.tag_id == tag_id, ImageTag.status == TagStatus.confirmed
            )
        ).scalars()
    ]


__all__ = [
    "AssignStats",
    "CharacterSuggestionStats",
    "Image",
    "RecheckCharacterStats",
    "apply_cluster_name",
    "apply_weak_labels",
    "assign_pending",
    "bulk_accept",
    "calibrate_thresholds",
    "character_stats",
    "find_character_suggestions",
    "has_named_characters",
    "named_clusters",
    "recheck_character",
    "refresh_weak_label",
    "review_queue",
    "spot_check",
]

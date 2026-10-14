"""Assign new detections to already-named characters.

Two mechanisms, both calibrated in *CCIP difference* space (lower = same character) with
cosine fallbacks for the degraded embedder:

* centroid match  - cheap, always available
* kNN vote        - median difference against a sample of the character's confirmed crops,
                    which survives outfit/style drift better than a single centroid

Above ``assign_confirm_*`` the detection is ``confirmed`` with source ``knn``; in the middle
band it becomes ``suggested`` and lands in the review queue; below it, it stays in the
unassigned pool for the next clustering pass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource
from app.ml.embed import Embedder, cosine_distance
from app.models import Cluster, Detection, ImageTag, Tag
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
class NamedCluster:
    cluster_id: int
    tag_id: int
    name: str
    centroid: np.ndarray
    samples: np.ndarray | None = None


def named_clusters(session: Session, with_samples: bool = True) -> list[NamedCluster]:
    rows = session.execute(
        select(Cluster.id, Cluster.named_tag_id, Cluster.centroid, Tag.name)
        .join(Tag, Tag.id == Cluster.named_tag_id)
        .where(Cluster.state == ClusterState.named)
        .where(Cluster.named_tag_id.isnot(None))
        .where(Cluster.centroid.isnot(None))
    ).all()

    out: list[NamedCluster] = []
    for cluster_id, tag_id, centroid, name in rows:
        entry = NamedCluster(
            cluster_id=cluster_id,
            tag_id=tag_id,
            name=name,
            centroid=np.asarray(centroid, dtype=np.float32),
        )
        if with_samples:
            feats = [
                f
                for f in session.execute(
                    select(Detection.embedding)
                    .where(
                        Detection.cluster_id == cluster_id,
                        Detection.embedding.isnot(None),
                        Detection.status == DetectionStatus.confirmed,
                    )
                    .limit(_MAX_SAMPLES_PER_CHARACTER)
                )
                .scalars()
                .all()
            ]
            if len(feats) >= 2:
                entry.samples = np.asarray(feats, dtype=np.float32)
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
        confirm = getattr(embedder, "same_threshold", None) or settings.assign_confirm_diff
        # Never confirm looser than the calibrated same-character threshold.
        confirm = min(confirm, settings.assign_confirm_diff)
        return confirm, max(settings.assign_suggest_diff, confirm), True
    return settings.assign_confirm_sim, settings.assign_suggest_sim, False


def score_against(
    embedder: Embedder, feat: np.ndarray, target: NamedCluster, use_diff: bool
) -> tuple[float, float]:
    """Return (score, confidence) for one detection against one named cluster.

    Uses the kNN median when the character has confirmed samples, else the centroid.
    """
    if use_diff:
        if target.samples is not None:
            diffs = embedder.differences(np.vstack([feat.reshape(1, -1), target.samples]))[0, 1:]
            score = float(np.median(diffs))
        else:
            score = pair_difference(embedder, feat, target.centroid)
        return score, float(max(0.0, 1.0 - score))

    sim = float(
        np.dot(feat, target.centroid)
        / (np.linalg.norm(feat) * np.linalg.norm(target.centroid) + 1e-9)
    )
    if target.samples is not None:
        sims = (
            target.samples
            @ feat
            / (np.linalg.norm(target.samples, axis=1) * np.linalg.norm(feat) + 1e-9)
        )
        sim = max(sim, float(np.median(sims)))
    return sim, sim


def assign_pending(
    session: Session, embedder: Embedder, *, limit: int | None = None
) -> AssignStats:
    """Incrementally assign unassigned detections to named characters."""
    stats = AssignStats()
    targets = named_clusters(session)
    if not targets:
        return stats

    confirm, suggest, use_diff = _thresholds(embedder)

    rows = session.execute(
        select(Detection.id, Detection.embedding, Detection.cluster_id)
        .where(Detection.embedding.isnot(None))
        .where(Detection.status.in_([DetectionStatus.unassigned, DetectionStatus.suggested]))
        .order_by(Detection.id)
        .limit(limit or 500)
    ).all()
    stats.considered = len(rows)

    feats = np.asarray([r[1] for r in rows], dtype=np.float32)
    # One matrix for all targets x all detections: the metric head is batched, and cosine is
    # a single matmul. Much faster than per-detection calls.
    target_feats = np.asarray([t.centroid for t in targets], dtype=np.float32)
    if use_diff:
        matrix = embedder.differences(np.vstack([target_feats, feats]))[
            : len(targets), len(targets) :
        ]
    else:
        norm_t = target_feats / (np.linalg.norm(target_feats, axis=1, keepdims=True) + 1e-9)
        norm_f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        matrix = 1.0 - (norm_t @ norm_f.T)  # cosine distance, so lower is better

    for i, row in enumerate(rows):
        best = int(np.argmin(matrix[:, i]))
        score = float(matrix[best, i])

        # kNN refinement for the single best candidate only (keeps cost linear).
        target = targets[best]
        if target.samples is not None:
            refined, confidence = score_against(embedder, feats[i], target, use_diff)
            score = min(score, refined) if use_diff else max(score, refined)
        else:
            confidence = max(0.0, 1.0 - score)

        if use_diff:
            is_confirmed = score <= confirm
            is_suggested = score <= suggest
        else:
            similarity = 1.0 - score
            is_confirmed = similarity >= confirm
            is_suggested = similarity >= suggest

        if not is_suggested:
            stats.unmatched += 1
            continue

        session.execute(
            update(Detection)
            .where(Detection.id == row[0])
            .values(
                cluster_id=target.cluster_id,
                character_tag_id=target.tag_id,
                status=DetectionStatus.confirmed if is_confirmed else DetectionStatus.suggested,
                source=TagSource.knn,
                confidence=round(min(max(confidence, 0.0), 1.0), 4),
            )
        )
        if is_confirmed:
            stats.confirmed += 1
        else:
            stats.suggested += 1

    session.commit()
    log.info(
        "Assign: %d considered -> %d confirmed, %d suggested, %d unmatched",
        stats.considered,
        stats.confirmed,
        stats.suggested,
        stats.unmatched,
    )
    return stats


def propagate_cluster_names(session: Session) -> int:
    """Give every detection in a named cluster its character tag (idempotent)."""
    result = session.execute(
        update(Detection)
        .where(Detection.cluster_id.in_(select(Cluster.id).where(Cluster.named_tag_id.isnot(None))))
        .where(Detection.character_tag_id.is_(None))
        .values(
            character_tag_id=select(Cluster.named_tag_id)
            .where(Cluster.id == Detection.cluster_id)
            .scalar_subquery()
        )
    )
    session.commit()
    return int(result.rowcount or 0)


def apply_weak_labels(session: Session) -> int:
    """Bootstrap ``weak_label`` from the WD14 character tag with the highest score on the image.

    Weak labels are hints only: they pre-fill the inbox and let us measure cluster purity,
    but they never set ``character_tag_id`` on their own.
    """
    rows = session.execute(
        select(ImageTag.image_id, Tag.name, ImageTag.confidence)
        .join(Tag, Tag.id == ImageTag.tag_id)
        .where(Tag.category == TagCategory.character)
        .where(ImageTag.source.in_([TagSource.wd14, TagSource.import_]))
        .where(ImageTag.status != "rejected")
        .order_by(ImageTag.image_id, ImageTag.confidence.desc())
    ).all()

    best: dict[int, str] = {}
    for image_id, name, _score in rows:
        best.setdefault(image_id, name)
    if not best:
        return 0

    updated = 0
    for image_id, name in best.items():
        result = session.execute(
            update(Detection)
            .where(Detection.image_id == image_id)
            .where(Detection.weak_label.is_(None))
            .values(weak_label=name)
        )
        updated += int(result.rowcount or 0)
    session.commit()
    return updated


def review_queue(session: Session, *, limit: int = 100, offset: int = 0):
    """Suggested detections, most ambiguous first (the spec's "needs review" queue)."""
    return (
        session.execute(
            select(Detection)
            .where(Detection.status == DetectionStatus.suggested)
            .order_by(Detection.confidence.asc(), Detection.id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )


def bulk_accept(session: Session, *, min_confidence: float = 0.85) -> int:
    """Accept every suggestion at or above ``min_confidence`` (inbox bulk action)."""
    result = session.execute(
        update(Detection)
        .where(Detection.status == DetectionStatus.suggested)
        .where(Detection.confidence >= min_confidence)
        .values(status=DetectionStatus.confirmed)
    )
    session.commit()
    return int(result.rowcount or 0)


def character_stats(session: Session) -> dict[str, int]:
    total = session.execute(select(func.count()).select_from(Detection)).scalar_one()
    confirmed = session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.status == DetectionStatus.confirmed)
    ).scalar_one()
    suggested = session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.status == DetectionStatus.suggested)
    ).scalar_one()
    characters = session.execute(
        select(func.count()).select_from(Cluster).where(Cluster.state == ClusterState.named)
    ).scalar_one()
    return {
        "detections": int(total),
        "confirmed": int(confirmed),
        "suggested": int(suggested),
        "characters": int(characters),
    }

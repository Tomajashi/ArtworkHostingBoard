"""Group character crops into clusters.

Only *unassigned* detections are ever clustered: a confirmed or ignored detection keeps
its cluster forever (human decisions are ground truth). The pairwise distance matrix comes
from CCIP's own metric head when available, which is what the model's published thresholds
(``cluster.json``) were tuned against; otherwise cosine distance with a conservative eps is
used and every resulting cluster is flagged for review.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource
from app.ml.embed import Embedder, cosine_distance
from app.models import Cluster, Detection, ImageTag, Tag
from app.settings import settings

log = logging.getLogger(__name__)

# Detections in these states are frozen: re-clustering must not move them.
FROZEN_STATES = (DetectionStatus.confirmed, DetectionStatus.ignored, DetectionStatus.rejected)


@dataclass
class ClusterStats:
    detections: int = 0
    clusters: int = 0
    named: int = 0
    noise: int = 0


def _features(rows: list[list[float]]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32)


def _cluster_labels(dist: np.ndarray, embedder: Embedder) -> np.ndarray:
    """Run OPTICS/DBSCAN on a precomputed distance matrix."""
    n = dist.shape[0]
    method = settings.cluster_method
    if not getattr(embedder, "has_metric", True):
        method = "cosine"

    if method == "cosine":
        eps = settings.cluster_cosine_eps
        min_samples = 2
    else:
        eps = getattr(embedder, "optics_eps", None) or settings.cluster_cosine_eps
        min_samples = getattr(embedder, "optics_min_samples", 5)

    if n <= min_samples:
        # Too few points for the calibrated parameters; be permissive rather than crash.
        min_samples = max(1, min(2, n))

    if method == "dbscan" or n < max(4, min_samples + 2):
        from sklearn.cluster import DBSCAN

        return DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(dist)

    from sklearn.cluster import OPTICS

    return OPTICS(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(dist)


def run_clustering(
    session: Session, embedder: Embedder, *, limit: int | None = None
) -> ClusterStats:
    """Cluster one batch of unassigned detections. Call repeatedly until it returns 0."""
    batch = limit or settings.cluster_batch
    rows = session.execute(
        select(Detection.id, Detection.image_id, Detection.embedding)
        .where(Detection.embedding.isnot(None))
        .where(Detection.cluster_id.is_(None))
        .where(Detection.status.notin_(FROZEN_STATES))
        .order_by(Detection.id)
        .limit(batch)
    ).all()

    stats = ClusterStats(detections=len(rows))
    if len(rows) < settings.cluster_min_size:
        return stats

    ids = [r[0] for r in rows]
    image_ids = {r[0]: r[1] for r in rows}
    feats = _features([r[2] for r in rows])

    dist = embedder.differences(feats)
    if dist.shape != (len(rows), len(rows)):
        log.warning("Distance matrix shape %s unexpected; using cosine", dist.shape)
        dist = cosine_distance(feats)
    # Distances must be non-negative and symmetric for precomputed metrics.
    dist = (dist + dist.T) / 2.0
    dist = np.clip(dist, 0.0, None)
    np.fill_diagonal(dist, 0.0)

    labels = _cluster_labels(dist, embedder)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        if label == -1:
            stats.noise += 1
            continue
        groups[int(label)].append(idx)

    degraded = not getattr(embedder, "has_metric", True)
    for members in groups.values():
        if len(members) < settings.cluster_min_size:
            stats.noise += len(members)
            continue
        centroid = feats[members].mean(axis=0)
        sub = dist[np.ix_(members, members)]
        intra = float((sub.sum() - np.trace(sub)) / max(len(members) * (len(members) - 1), 1))
        cluster = Cluster(
            size=len(members),
            cohesion=float(max(0.0, 1.0 - intra)),
            state=ClusterState.new,
            centroid=[float(v) for v in centroid],
            review_needed=1 if degraded else 0,
        )
        session.add(cluster)
        session.flush()
        stats.clusters += 1

        session.execute(
            update(Detection)
            .where(Detection.id.in_([ids[i] for i in members]))
            .values(cluster_id=cluster.id)
        )
        _suggest_name(session, cluster, [image_ids[i] for i in members])
        if cluster.named_tag_id is not None:
            stats.named += 1

    session.commit()
    log.info(
        "Clustering: %d detections -> %d clusters (%d noise, %d pre-named)",
        stats.detections,
        stats.clusters,
        stats.noise,
        stats.named,
    )
    return stats


def _suggest_name(session: Session, cluster: Cluster, member_image_ids: list[int]) -> None:
    """Suggest a name from the WD14 character tags the cluster's images already share.

    This is only a *suggestion*: naming a cluster is a human action (or a bulk-accept in the
    inbox), because a wrong character name pollutes search results everywhere.
    """
    total = len(set(member_image_ids))
    if total == 0:
        return

    counts = dict(
        session.execute(
            select(Tag.name, func.count(func.distinct(ImageTag.image_id)))
            .join(ImageTag, ImageTag.tag_id == Tag.id)
            .where(ImageTag.image_id.in_(member_image_ids))
            .where(Tag.category == TagCategory.character)
            .where(ImageTag.status != "rejected")
            .where(ImageTag.source.in_([TagSource.wd14, TagSource.import_, TagSource.manual]))
            .group_by(Tag.name)
            .order_by(func.count(func.distinct(ImageTag.image_id)).desc())
            .limit(5)
        ).all()
    )
    if not counts:
        return

    name, hits = max(counts.items(), key=lambda kv: kv[1])
    cluster.suggested_name = name
    cluster.suggested_score = hits / total

    # A cluster that already agrees with an existing character tag is pre-linked so the
    # inbox can show "same as <tag>" and offer merge instead of a duplicate name.
    existing = session.execute(
        select(Tag).where(Tag.name == name, Tag.category == TagCategory.character)
    ).scalar_one_or_none()
    if existing is not None and cluster.suggested_score >= settings.cluster_name_majority:
        named = session.execute(
            select(Cluster)
            .where(Cluster.named_tag_id == existing.id, Cluster.id != cluster.id)
            .limit(1)
        ).scalar_one_or_none()
        if named is not None:
            cluster.suggested_name = f"{name} (merge with cluster #{named.id}?)"


def pending_count(session: Session) -> int:
    return session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.embedding.isnot(None))
        .where(Detection.cluster_id.is_(None))
        .where(Detection.status.notin_(FROZEN_STATES))
    ).scalar_one()


def recompute_centroid(session: Session, cluster_id: int, embedder: Embedder | None = None) -> None:
    """Refresh centroid/size/cohesion after manual moves, splits or merges."""
    feats = [
        row[0]
        for row in session.execute(
            select(Detection.embedding).where(
                Detection.cluster_id == cluster_id, Detection.embedding.isnot(None)
            )
        ).all()
        if row[0] is not None
    ]
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        return
    if not feats:
        cluster.centroid = None
        cluster.size = 0
        cluster.cohesion = 0.0
        session.commit()
        return
    arr = np.asarray(feats, dtype=np.float32)
    cluster.size = int(arr.shape[0])
    cluster.centroid = [float(v) for v in arr.mean(axis=0)]
    if arr.shape[0] >= 2:
        dist = cosine_distance(arr)
        intra = float((dist.sum() - np.trace(dist)) / (arr.shape[0] * (arr.shape[0] - 1)))
        cluster.cohesion = float(max(0.0, 1.0 - intra))
    else:
        cluster.cohesion = 1.0
    session.commit()

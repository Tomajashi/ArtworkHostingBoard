"""Group character crops into clusters.

Only *unassigned* detections that are not in any cluster yet are clustered: confirmed,
ignored and rejected detections never move (human decisions are ground truth). The pairwise
distance matrix comes from CCIP's own metric head when available, which is what the model's
published parameters (``cluster.json``) were tuned against; the call mirrors
``imgutils.metrics.ccip.ccip_clustering`` (OPTICS with ``max_eps``). Without the metric head,
cosine distance with a conservative eps is used and every cluster is flagged for review.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app import native
from app.enums import ClusterState, DetectionStatus, TagCategory, TagSource, TagStatus
from app.ml.embed import Embedder, cosine_distance
from app.models import EMBED_DIM, Cluster, Detection, ImageTag, Tag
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


def merge_features(feats: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """``imgutils.metrics.ccip.ccip_merge``: mean direction, mean length (optionally weighted)."""
    feats = np.asarray(feats, dtype=np.float32)
    lengths = np.linalg.norm(feats, axis=-1)
    unit = feats / np.maximum(lengths, 1e-9).reshape(-1, 1)
    if weights is None:
        mean = unit.mean(axis=0)
        mean_len = float(lengths.mean())
    else:
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
        total_w = float(max(float(w.sum()), 1e-9))
        mean = (unit * w.reshape(-1, 1)).sum(axis=0) / total_w
        mean_len = float((lengths * w).sum() / total_w)
    return mean / max(float(np.linalg.norm(mean)), 1e-9) * mean_len


def cohesion_from_sum(unit_sum, n: int) -> float:
    """Mean pairwise cosine similarity from the sum of the unit vectors, in O(n).

    For unit vectors, sum_{i != j} u_i . u_j = |sum u|^2 - n, so 1 - mean pairwise cosine
    distance needs no N x N matrix (18k crops of one character made that 1.3 GB per click).
    """
    if n < 2:
        return 1.0
    total = np.asarray(unit_sum, dtype=np.float64)
    sim = (float(total @ total) - n) / (n * (n - 1))
    return float(min(1.0, max(0.0, sim)))


def cohesion_of(feats: np.ndarray) -> float:
    """1 - mean pairwise cosine distance; one scale for the inbox regardless of backend."""
    feats = np.asarray(feats, dtype=np.float64)
    if len(feats) < 2:
        return 1.0
    unit = feats / np.maximum(np.linalg.norm(feats, axis=-1), 1e-9).reshape(-1, 1)
    return cohesion_from_sum(unit.sum(axis=0), len(feats))


def _cluster_labels(dist: np.ndarray, embedder: Embedder) -> np.ndarray:
    """Run OPTICS/DBSCAN on a precomputed distance matrix."""
    n = dist.shape[0]
    method = settings.cluster_method
    if not getattr(embedder, "has_metric", True):
        method = "cosine"

    if method == "cosine":
        eps, min_samples = settings.cluster_cosine_eps, 2
    elif method == "dbscan":
        eps = getattr(embedder, "dbscan_eps", None) or settings.cluster_cosine_eps
        min_samples = 2
    else:
        eps = getattr(embedder, "optics_eps", None) or settings.cluster_cosine_eps
        # CCIP's published min_samples=5 never surfaces a character with fewer than five
        # appearances; the long tail is exactly what the inbox is for (docs/adr/0004).
        min_samples = settings.cluster_min_samples

    if n <= min_samples:
        # Too few points for the calibrated parameters; be permissive rather than crash.
        min_samples = max(1, min(2, n))

    if method in ("dbscan", "cosine") or n < max(4, min_samples + 2):
        if native.enabled():
            return native.dbscan(dist, eps, min_samples)
        from sklearn.cluster import DBSCAN

        return DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(dist)

    # max_eps (not eps): the default "xi" extraction ignores eps entirely.
    min_cluster_size = max(2, min(settings.cluster_min_size, n))
    if native.enabled():
        # the same algorithm and labels; scikit-learn walks the points in a Python loop
        return native.optics(dist, min_samples, eps, min_cluster_size)

    from sklearn.cluster import OPTICS

    return OPTICS(
        max_eps=eps,
        min_samples=min_samples,
        min_cluster_size=min_cluster_size,
        metric="precomputed",
    ).fit_predict(dist)


def _hnsw_noise_neighbors(
    session: Session,
    seed_rows: list[Any],
    seen_ids: set[int],
    budget: int,
) -> list[Any]:
    """On Postgres, pull nearest previously-noise unassigned crops via pgvector HNSW.

    Allows characters whose appearances are spread across separate clustering batches
    to still meet and form a cluster without re-scanning the entire noise pool.
    """
    if budget <= 0 or session.get_bind().dialect.name != "postgresql":
        return []
    found: dict[int, Any] = {}
    per_seed = max(2, min(6, budget // max(len(seed_rows), 1) + 1))
    # Sample up to 64 seeds evenly so HNSW queries stay fast (~ms each).
    step = max(1, len(seed_rows) // 64)
    for row in seed_rows[::step]:
        if len(found) >= budget:
            break
        emb = row[2]
        neighbors = session.execute(
            select(Detection.id, Detection.image_id, Detection.embedding, Detection.weak_label)
            .where(Detection.embedding.isnot(None))
            .where(Detection.cluster_id.is_(None))
            .where(Detection.status == DetectionStatus.unassigned)
            .where(Detection.clustered_at.isnot(None))
            .order_by(Detection.embedding.cosine_distance(emb))
            .limit(per_seed)
        ).all()
        for n in neighbors:
            nid = int(n[0])
            if nid not in seen_ids and nid not in found:
                found[nid] = n
                if len(found) >= budget:
                    break
    return list(found.values())


def run_clustering(
    session: Session, embedder: Embedder, *, limit: int | None = None
) -> ClusterStats:
    """Cluster one batch of unvisited unassigned detections.

    Every visited detection is stamped with ``clustered_at`` so noise points never
    stall the head of the queue; on Postgres, HNSW pulls nearby prior noise points so
    characters spread across batches can still cluster together.
    """
    import datetime as dt

    batch = limit or settings.cluster_batch
    rows = list(
        session.execute(
            select(Detection.id, Detection.image_id, Detection.embedding, Detection.weak_label)
            .where(Detection.embedding.isnot(None))
            .where(Detection.cluster_id.is_(None))
            .where(Detection.status == DetectionStatus.unassigned)
            .where(Detection.clustered_at.is_(None))
            .order_by(Detection.id)
            .limit(batch)
        ).all()
    )

    stats = ClusterStats(detections=len(rows))
    if not rows:
        return stats
    seed_ids = [int(r[0]) for r in rows]
    now = dt.datetime.now(dt.UTC)
    if len(rows) < settings.cluster_min_size:
        # Still try pulling nearby prior noise on Postgres so a single new crop can join
        # previously isolated crops of the same character.
        extra = _hnsw_noise_neighbors(session, rows, set(seed_ids), min(batch - len(rows), 256))
        if len(rows) + len(extra) < settings.cluster_min_size:
            session.execute(
                update(Detection).where(Detection.id.in_(seed_ids)).values(clustered_at=now)
            )
            session.commit()
            stats.noise = len(rows)
            return stats
        rows.extend(extra)
    else:
        extra = _hnsw_noise_neighbors(
            session, rows, set(seed_ids), min(max(0, batch - len(rows)), 256)
        )
        rows.extend(extra)

    ids = [r[0] for r in rows]
    image_ids = {r[0]: r[1] for r in rows}
    weak = {r[0]: r[3] for r in rows}
    feats = np.asarray([r[2] for r in rows], dtype=np.float32)

    dist = embedder.differences(feats)
    if dist.shape != (len(rows), len(rows)):
        log.warning("Distance matrix shape %s unexpected; using cosine", dist.shape)
        dist = cosine_distance(feats)
    # Distances must be non-negative and symmetric for precomputed metrics.
    if native.enabled() and dist.dtype == np.float32:
        dist = native.symmetrize_distance(dist)
    else:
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
        member_ids = [ids[i] for i in members]
        cluster = Cluster(
            size=len(members),
            cohesion=cohesion_of(feats[members]),
            state=ClusterState.new,
            centroid=[float(v) for v in merge_features(feats[members])],
            review_needed=1 if degraded else 0,
        )
        session.add(cluster)
        session.flush()
        stats.clusters += 1
        session.execute(
            update(Detection)
            .where(Detection.id.in_(member_ids))
            .values(cluster_id=cluster.id, clustered_at=now)
        )
        suggest_name(
            session,
            cluster,
            [weak[i] for i in member_ids],
            [image_ids[i] for i in member_ids],
        )
        if cluster.suggested_name:
            stats.named += 1

    # Mark all visited detections (including noise) so subsequent passes advance past them.
    session.execute(update(Detection).where(Detection.id.in_(seed_ids)).values(clustered_at=now))
    session.commit()
    log.info(
        "Clustering: %d detections -> %d clusters (%d noise, %d with a suggested name)",
        stats.detections,
        stats.clusters,
        stats.noise,
        stats.named,
    )
    return stats


def suggest_name(
    session: Session,
    cluster: Cluster,
    weak_labels: list[str | None],
    member_image_ids: list[int],
) -> None:
    """Suggest a name by majority vote of the members' weak labels (spec section 3).

    Weak labels only exist on solo images where WD14 was confident, so they are the
    trustworthy signal. Without any, fall back to the WD14 character tags on the member
    images at a discounted score. This is only ever a *suggestion*.
    """
    labelled = [w for w in weak_labels if w]
    if labelled:
        name, hits = Counter(labelled).most_common(1)[0]
        cluster.suggested_name = name
        cluster.suggested_score = round(hits / max(len(labelled), 1), 4)
        return

    total = len(set(member_image_ids))
    if total == 0:
        return
    row = session.execute(
        select(Tag.name, func.count(func.distinct(ImageTag.image_id)).label("n"))
        .join(ImageTag, ImageTag.tag_id == Tag.id)
        .where(ImageTag.image_id.in_(set(member_image_ids)))
        .where(Tag.category == TagCategory.character)
        .where(ImageTag.status == TagStatus.confirmed)
        .where(ImageTag.source.in_([TagSource.wd14, TagSource.import_]))
        .group_by(Tag.name)
        .order_by(func.count(func.distinct(ImageTag.image_id)).desc(), Tag.name)
        .limit(1)
    ).first()
    if row is None:
        return
    cluster.suggested_name = row[0]
    # Multi-character images make this noisy, so it never reaches the merge majority alone.
    cluster.suggested_score = round(0.5 * row[1] / total, 4)


def _weak_majority(session: Session, cluster_id: int) -> tuple[str | None, float, int]:
    counts = Counter(
        w
        for w in session.execute(
            select(Detection.weak_label).where(
                Detection.cluster_id == cluster_id, Detection.weak_label.isnot(None)
            )
        ).scalars()
        if w
    )
    if not counts:
        return None, 0.0, 0
    name, hits = counts.most_common(1)[0]
    return name, hits / sum(counts.values()), hits


def merge_by_weak_label(session: Session) -> int:
    """Merge *new* clusters that agree on the same weak label (spec section 3, point b).

    The same character in two outfits often lands in two clusters; when both are dominated
    by the same confident WD14 name they are folded into the larger one. Named clusters are
    never touched, and nothing is named automatically.
    """
    by_name: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for cluster_id, size in session.execute(
        select(Cluster.id, Cluster.size).where(Cluster.state == ClusterState.new)
    ).all():
        name, share, hits = _weak_majority(session, cluster_id)
        if name and hits >= 2 and share >= settings.cluster_name_majority:
            by_name[name].append((size, cluster_id))

    merged = 0
    for name, clusters in by_name.items():
        if len(clusters) < 2:
            continue
        clusters.sort(reverse=True)
        target_id = clusters[0][1]
        source_ids = [cid for _size, cid in clusters[1:]]
        session.execute(
            update(Detection)
            .where(Detection.cluster_id.in_(source_ids))
            .values(cluster_id=target_id)
        )
        session.execute(delete(Cluster).where(Cluster.id.in_(source_ids)))
        recompute_centroid(session, target_id, commit=False)
        target = session.get(Cluster, target_id)
        if target is not None:
            target.suggested_name = name
            target.suggested_score = round(_weak_majority(session, target_id)[1], 4)
        merged += len(source_ids)
        log.info("merged %d cluster(s) into #%d by weak label %r", len(source_ids), target_id, name)
    session.commit()
    return merged


def pending_count(session: Session) -> int:
    return session.execute(
        select(func.count())
        .select_from(Detection)
        .where(Detection.embedding.isnot(None))
        .where(Detection.cluster_id.is_(None))
        .where(Detection.status == DetectionStatus.unassigned)
        .where(Detection.clustered_at.is_(None))
    ).scalar_one()


def recompute_centroid(
    session: Session, cluster_id: int, embedder: Embedder | None = None, *, commit: bool = True
) -> None:
    """Refresh centroid/size/cohesion after manual moves, splits or merges.

    The centroid is built from confirmed members when there are any, so a single
    mis-assigned crop in a large cluster cannot drag the character's reference point.
    On Postgres the sums are taken in the database: one vector comes back instead of every
    member's (a review click on a big character used to ship thousands of embeddings).
    """
    if session.get_bind().dialect.name == "postgresql":
        _recompute_in_database(session, cluster_id)
        if commit:
            session.commit()
        else:
            session.flush()
        return
    rows = session.execute(
        select(Detection.embedding, Detection.status, Detection.is_master).where(
            Detection.cluster_id == cluster_id,
            Detection.status.notin_([DetectionStatus.rejected, DetectionStatus.ignored]),
        )
    ).all()
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        return
    cluster.size = len(rows)
    feats = [r[0] for r in rows if r[0] is not None]
    confirmed = [
        (r[0], bool(r[2])) for r in rows if r[0] is not None and r[1] == DetectionStatus.confirmed
    ]
    if not feats:
        cluster.centroid = None
        cluster.cohesion = 0.0
    else:
        arr = np.asarray(feats, dtype=np.float32)
        if confirmed:
            master_w = max(1.0, float(settings.master_weight))
            basis = np.asarray([e for e, _m in confirmed], dtype=np.float32)
            weights = np.asarray([master_w if m else 1.0 for _e, m in confirmed], dtype=np.float32)
            cluster.centroid = [float(v) for v in merge_features(basis, weights=weights)]
        else:
            cluster.centroid = [float(v) for v in merge_features(arr)]
        cluster.cohesion = cohesion_of(arr)
    if commit:
        session.commit()
    else:
        session.flush()


def _recompute_in_database(session: Session, cluster_id: int) -> None:
    """recompute_centroid with pgvector aggregates: same maths as merge_features/cohesion_of."""
    cluster = session.get(Cluster, cluster_id)
    if cluster is None:
        return
    live = (
        Detection.cluster_id == cluster_id,
        Detection.status.notin_([DetectionStatus.rejected, DetectionStatus.ignored]),
    )
    confirmed = Detection.status == DetectionStatus.confirmed
    master_conf = confirmed & Detection.is_master.is_(True)
    regular_conf = confirmed & Detection.is_master.is_(False)
    unit = func.l2_normalize(Detection.embedding)
    vec_len = func.vector_norm(Detection.embedding)
    (
        size,
        n,
        unit_sum,
        mean_len,
        n_reg,
        reg_sum,
        reg_len_sum,
        n_master,
        master_sum,
        master_len_sum,
    ) = session.execute(
        select(
            func.count(),
            func.count(Detection.embedding),
            func.sum(unit, type_=Vector(EMBED_DIM)),
            func.avg(vec_len),
            func.count(Detection.embedding).filter(regular_conf),
            func.sum(unit, type_=Vector(EMBED_DIM)).filter(regular_conf),
            func.sum(vec_len).filter(regular_conf),
            func.count(Detection.embedding).filter(master_conf),
            func.sum(unit, type_=Vector(EMBED_DIM)).filter(master_conf),
            func.sum(vec_len).filter(master_conf),
        ).where(*live)
    ).one()
    cluster.size = int(size)
    if not n:
        cluster.centroid = None
        cluster.cohesion = 0.0
        return
    if n_reg or n_master:
        master_w = max(1.0, float(settings.master_weight))
        direction = np.zeros(EMBED_DIM, dtype=np.float64)
        total_w = 0.0
        len_sum = 0.0
        if n_reg and reg_sum is not None:
            direction += np.asarray(reg_sum, dtype=np.float64)
            total_w += float(n_reg)
            len_sum += float(reg_len_sum or 0.0)
        if n_master and master_sum is not None:
            direction += master_w * np.asarray(master_sum, dtype=np.float64)
            total_w += master_w * float(n_master)
            len_sum += master_w * float(master_len_sum or 0.0)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        basis_len = len_sum / max(total_w, 1e-9)
        cluster.centroid = [float(v) for v in direction * basis_len]
    else:
        direction = np.asarray(unit_sum, dtype=np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        cluster.centroid = [float(v) for v in direction * float(mean_len)]
    cluster.cohesion = cohesion_from_sum(unit_sum, int(n))

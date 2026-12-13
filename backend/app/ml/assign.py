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
from sqlalchemy import func, select, update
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
class NamedCluster:
    cluster_id: int
    tag_id: int
    name: str
    centroid: np.ndarray
    samples: np.ndarray | None = None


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

    samples: dict[int, list] = {}
    if with_samples and rows:
        # The newest confirmed crops of every named cluster in ONE query (a per-cluster
        # query was thousands of round trips, re-run for every page of assignments).
        ranked = (
            select(
                Detection.cluster_id.label("cluster_id"),
                Detection.embedding.label("embedding"),
                func.row_number()
                .over(partition_by=Detection.cluster_id, order_by=Detection.id.desc())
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
        for cluster_id, embedding in session.execute(
            select(ranked.c.cluster_id, ranked.c.embedding).where(
                ranked.c.rank <= _MAX_SAMPLES_PER_CHARACTER
            )
        ).all():
            samples.setdefault(int(cluster_id), []).append(embedding)

    out: list[NamedCluster] = []
    for cluster_id, tag_id, centroid, name in rows:
        entry = NamedCluster(
            cluster_id=cluster_id,
            tag_id=tag_id,
            name=name,
            centroid=np.asarray(centroid, dtype=np.float32),
        )
        feats = samples.get(int(cluster_id), [])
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
        # The defaults sit below CCIP's published same-character threshold (0.1785) on
        # purpose; `board calibrate` / the settings page tune them to the user's library.
        confirm = settings.assign_confirm_diff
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
            k = min(settings.knn_k, len(diffs))
            score = float(np.median(np.sort(diffs)[:k]))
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
        k = min(settings.knn_k, len(sims))
        sim = max(sim, float(np.median(np.sort(sims)[::-1][:k])))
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
        if target.samples is not None:
            refined, _conf = score_against(embedder, feats[i], target, use_diff)
            score = min(score, refined if use_diff else 1.0 - refined)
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
    "Image",
    "apply_cluster_name",
    "apply_weak_labels",
    "assign_pending",
    "bulk_accept",
    "calibrate_thresholds",
    "character_stats",
    "has_named_characters",
    "named_clusters",
    "refresh_weak_label",
    "review_queue",
    "spot_check",
]

"""Phase 0 model evaluation over a bounded, optionally labelled image sample."""

from __future__ import annotations

import base64
import csv
import html
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..ml.cluster import _cluster_labels
from ..ml.detect import select_crops
from ..ml.embed import Embedder
from ..ml.wd14 import Wd14Tagger
from ..models import Image as ImageRow
from ..settings import settings
from ..tasks.handlers import get_detector, open_source

log = logging.getLogger(__name__)


@dataclass
class SampleResult:
    image_id: int
    path: str
    thumb: str
    detected: int = 0
    wd_names: list[str] = field(default_factory=list)
    cluster_ids: list[int] = field(default_factory=list)


def _read_labels(path: Path | None) -> dict[int, list[dict[str, Any]]]:
    if path is None:
        return {}
    labels: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            try:
                image_id = int(row["image_id"])
            except (KeyError, ValueError) as exc:
                raise ValueError("label CSV requires an integer image_id column") from exc
            kind = row.get("kind", "character").strip().lower()
            label: dict[str, Any] = {"kind": kind, "name": row.get("name", "").strip()}
            coords = [row.get(k, "").strip() for k in ("x", "y", "w", "h")]
            if any(coords):
                if not all(coords):
                    raise ValueError(f"image_id={image_id}: bbox needs x,y,w,h")
                label["bbox"] = tuple(float(v) for v in coords)
            labels[image_id].append(label)
    return labels


def _jpeg_data(image: Image.Image) -> str:
    thumb = image.convert("RGB").copy()
    thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _cluster_purity(cluster_ids: list[int], labels: list[str | None]) -> tuple[float | None, int]:
    groups: dict[int, Counter[str]] = defaultdict(Counter)
    for cluster_id, label in zip(cluster_ids, labels, strict=True):
        if cluster_id >= 0 and label:
            groups[cluster_id][label] += 1
    known = sum(sum(counts.values()) for counts in groups.values())
    if known == 0:
        return None, 0
    correct = sum(max(counts.values()) for counts in groups.values())
    return correct / known, known


def run_evaluation(
    session: Session,
    *,
    limit: int,
    out_path: Path,
    labels_path: Path | None = None,
    sample: str = "random",
    skip_tagger: bool = False,
    progress_cb=None,
) -> dict[str, Any]:
    """Run detector, WD14, CCIP and clustering without mutating library metadata."""
    if sample not in {"random", "oldest"}:
        raise ValueError("sample must be 'random' or 'oldest'")
    annotations = _read_labels(labels_path)
    if sample == "random":
        ids = (
            session.execute(select(ImageRow.id).order_by(func.random()).limit(limit))
            .scalars()
            .all()
        )
        rows = session.execute(select(ImageRow).where(ImageRow.id.in_(ids))).scalars().all()
    else:
        rows = session.execute(select(ImageRow).order_by(ImageRow.id).limit(limit)).scalars().all()

    detector = get_detector()
    tagger = None if skip_tagger else Wd14Tagger()
    from ..ml.embed import build_embedder

    embedder: Embedder = build_embedder()
    results: list[SampleResult] = []
    features: list[np.ndarray] = []
    cluster_labels: list[str | None] = []
    detection_truth: list[tuple[int, tuple[float, float, float, float], str]] = []
    multi_expected = multi_detected = 0
    multi_bbox_images = multi_count_images = 0
    wd_total = wd_correct = 0
    distances_same: list[float] = []
    distances_different: list[float] = []

    for index, row in enumerate(rows, start=1):
        path, pil = open_source(row)
        boxes = select_crops(detector.detect(pil), pil.width, pil.height)
        wd_names: list[str] = []
        if tagger is not None:
            prediction = tagger.run([pil])[0]
            wd_names = sorted(prediction.characters, key=prediction.characters.get, reverse=True)

        expected = [a for a in annotations.get(row.id, []) if a["kind"] == "character"]
        if len(expected) >= 2:
            truth_boxes = [a["bbox"] for a in expected if a.get("bbox")]
            if len(truth_boxes) == len(expected):
                multi_bbox_images += 1
                matched: set[int] = set()
                candidates = sorted(
                    (
                        (_iou(box.normalized(pil.width, pil.height), truth), box_index)
                        for truth in truth_boxes
                        for box_index, box in enumerate(boxes)
                    ),
                    reverse=True,
                )
                for score, box_index in candidates:
                    if score < 0.5:
                        break
                    if box_index not in matched:
                        matched.add(box_index)
                multi_expected += len(truth_boxes)
                multi_detected += len(matched)
            else:
                multi_count_images += 1
                multi_expected += len(expected)
                multi_detected += min(len(boxes), len(expected))
        if expected and wd_names:
            truth_names = {a["name"] for a in expected if a["name"]}
            wd_total += len(truth_names)
            wd_correct += len(truth_names & set(wd_names))

        image_result = SampleResult(
            image_id=row.id,
            path=row.best_path or str(path),
            thumb=_jpeg_data(pil),
            detected=len(boxes),
            wd_names=wd_names,
        )
        crop_images: list[Image.Image] = []
        for box in boxes:
            x, y, w, h = box.normalized(pil.width, pil.height)
            crop_images.append(
                pil.crop(
                    (
                        int(x * pil.width),
                        int(y * pil.height),
                        int((x + w) * pil.width),
                        int((y + h) * pil.height),
                    )
                )
            )
            matching = [
                a for a in expected if a.get("bbox") and _iou((x, y, w, h), a["bbox"]) >= 0.5
            ]
            detection_truth.append((row.id, (x, y, w, h), matching[0]["name"] if matching else ""))
        if crop_images:
            vectors = embedder.embed(crop_images)
            for vector, (_, _, truth) in zip(vectors, detection_truth[-len(boxes) :], strict=True):
                features.append(np.asarray(vector, dtype=np.float32))
                cluster_labels.append(truth or None)
            image_result.cluster_ids = [-1] * len(boxes)
        results.append(image_result)
        if progress_cb:
            progress_cb(index, len(rows))

    cluster_ids: list[int] = []
    if features:
        matrix = np.asarray(features, dtype=np.float32)
        distances = embedder.differences(matrix)
        if distances.shape != (len(features), len(features)):
            from ..ml.embed import cosine_distance

            distances = cosine_distance(matrix)
        distances = np.maximum((distances + distances.T) / 2.0, 0.0)
        np.fill_diagonal(distances, 0.0)
        cluster_ids = [int(v) for v in _cluster_labels(distances, embedder)]
        distance_samples = min(len(cluster_ids), 300)
        for left in range(distance_samples):
            for right in range(left + 1, distance_samples):
                a, b = cluster_labels[left], cluster_labels[right]
                if a and b:
                    (distances_same if a == b else distances_different).append(
                        float(distances[left, right])
                    )
        offset = 0
        for result in results:
            count = result.detected
            result.cluster_ids = cluster_ids[offset : offset + count]
            offset += count

    purity, purity_samples = (
        _cluster_purity(cluster_ids, cluster_labels) if cluster_ids else (None, 0)
    )
    suggested = (
        float((np.percentile(distances_same, 95) + np.percentile(distances_different, 5)) / 2)
        if distances_same and distances_different
        else float(getattr(embedder, "same_threshold", settings.assign_confirm_diff))
    )
    summary = {
        "sampled_images": len(rows),
        "detector": detector.name,
        "embedder": embedder.name,
        "tagger": tagger.key if tagger else None,
        "multi_character_count_recall": (
            multi_detected / multi_expected if multi_expected else None
        ),
        "multi_character_expected": multi_expected,
        "multi_character_labeled_images": multi_bbox_images + multi_count_images,
        "multi_character_recall_basis": (
            "IoU>=0.5 bbox matching"
            if multi_bbox_images and not multi_count_images
            else "count proxy"
            if multi_count_images and not multi_bbox_images
            else "mixed bbox matching and count proxy"
            if multi_bbox_images and multi_count_images
            else "not measured (no multi-character labels)"
        ),
        "wd_character_name_recall": wd_correct / wd_total if wd_total else None,
        "wd_character_labels": wd_total,
        "cluster_purity": purity,
        "cluster_labelled_detections": purity_samples,
        "recommended_distance_threshold": suggested,
        "threshold_basis": (
            "labelled pair distances"
            if distances_same and distances_different
            else "model calibration"
        ),
        "labelled_same_pairs": len(distances_same),
        "labelled_different_pairs": len(distances_different),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_html_report(summary, results), encoding="utf-8")
    return summary


def _html_report(summary: dict[str, Any], results: list[SampleResult]) -> str:
    cards = []
    for result in results:
        cards.append(
            '<article><img src="'
            + result.thumb
            + '" alt="sample '
            + str(result.image_id)
            + '"><h3>#'
            + str(result.image_id)
            + " · "
            + str(result.detected)
            + " detections</h3><p>"
            + html.escape(", ".join(result.wd_names) or "No WD character labels")
            + "</p><p>Cluster IDs: "
            + html.escape(", ".join(str(value) for value in result.cluster_ids))
            + "</p><small>"
            + html.escape(result.path)
            + "</small></article>"
        )
    metrics = []
    for key, value in summary.items():
        if isinstance(value, float):
            value = f"{value:.3f}"
        metrics.append(
            f"<tr><th>{html.escape(key.replace('_', ' '))}</th>"
            f"<td>{html.escape(str(value))}</td></tr>"
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>Artwork Board Phase 0</title>'
        "<style>body{font:16px system-ui;background:#10131b;color:#e8eaf2;margin:2rem}"
        "table{border-collapse:collapse}td,th{padding:.5rem 1rem;border-bottom:1px solid #333}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:1rem}"
        "article{background:#1a1f2b;padding:.75rem;border-radius:12px;overflow:hidden}"
        "article img{width:100%;height:220px;object-fit:contain;background:#090b10}"
        "small{overflow-wrap:anywhere;color:#9ba4b8}</style></head><body>"
        "<h1>Phase 0 model evaluation</h1><p>Recall and purity are only measured when "
        "matching annotations were provided. Bounding-box annotations use IoU ≥ 0.5; "
        "unboxed multi-character labels provide a count-based recall proxy. Review the "
        "examples before tuning thresholds.</p><table>"
        + "".join(metrics)
        + '</table><h2>Sample images and predictions</h2><div class="grid">'
        + "".join(cards)
        + "</div></body></html>"
    )

"""Measure same-image vs variant separation on a real library (numbers only).

    docker compose exec -T worker python scripts/dup_calibrate.py

For candidate pairs (pHash within dedup_max_distance) it compares the 256 px thumbnails
at full resolution and prints the distribution of the worst-region difference, split by
whether the two files have the same pixel size and format (likely variants of one set)
or not (likely re-encodes / resizes). Use it to sanity-check the thresholds in
app/pipeline/dedup.py.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.models import Image  # noqa: E402
from app.pipeline.dedup import near_duplicate_groups, region_diff  # noqa: E402
from app.settings import settings  # noqa: E402


def main() -> None:
    with SessionLocal() as s:
        rows = s.execute(
            select(
                Image.id, Image.phash_int, Image.width, Image.height, Image.format, Image.size_bytes
            ).where(Image.phash_int.isnot(None), Image.trashed_at.is_(None))
        ).all()
    meta = {int(r[0]): r for r in rows}
    comps = near_duplicate_groups(
        [(int(r[0]), int(r[1])) for r in rows], settings.dedup_max_distance
    )
    rng = random.Random(1)
    pairs = []
    for comp in comps:
        if len(comp) <= 6:
            pairs += [(a, b) for i, a in enumerate(comp) for b in comp[i + 1 :]]
        else:
            pairs += [tuple(rng.sample(comp, 2)) for _ in range(6)]
    rng.shuffle(pairs)
    pairs = pairs[:4000]
    buckets: dict[str, list[float]] = {"same size+format": [], "different size/format": []}
    for a, b in pairs:
        worst = region_diff(a, b)
        if worst is None:
            continue
        ra, rb = meta[a], meta[b]
        key = (
            "same size+format"
            if (ra[2], ra[3], ra[4]) == (rb[2], rb[3], rb[4])
            else "different size/format"
        )
        buckets[key].append(worst)
    for key, values in buckets.items():
        if not values:
            continue
        arr = np.asarray(values)
        qs = np.percentile(arr, [10, 25, 50, 75, 90, 95])
        hist = np.histogram(arr, bins=[0, 4, 6, 8, 10, 12, 16, 20, 30, 50, 255])[0]
        print(f"{key}: n={len(arr)} percentiles(10,25,50,75,90,95)={np.round(qs, 1).tolist()}")
        print(f"   histogram [0,4,6,8,10,12,16,20,30,50,255]: {hist.tolist()}")


if __name__ == "__main__":
    main()

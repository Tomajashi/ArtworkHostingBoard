"""Check this app's ONNX pre/post-processing against dghs-imgutils with real weights.

    pip install -e "backend[imgutils]"
    python backend/scripts/verify_models.py --images path/to/some/anime/images

Uses MODELS_PATH (downloads allowed unless ALLOW_MODEL_DOWNLOAD=false) and reports the max
absolute difference of CCIP features and difference matrices, WD14 rating scores, and the
person boxes from both implementations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.detect import OnnxYoloDetector, select_crops  # noqa: E402
from app.ml.embed import CcipEmbedder  # noqa: E402
from app.ml.wd14 import Wd14Tagger  # noqa: E402
from app.pipeline.hashing import read_crop, to_rgb  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--tagger", default="wd-swinv2-tagger-v3")
    parser.add_argument("--detector", default="person_detect_v1.1_n")
    args = parser.parse_args()

    from imgutils.detect import detect_person
    from imgutils.metrics import ccip
    from imgutils.tagging import get_wd14_tags

    files = sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".png", ".webp"}
    )
    if not files:
        print("no images found")
        return 1
    detector = OnnxYoloDetector(args.detector)
    embedder = CcipEmbedder("ccip-caformer-24-randaug-pruned")
    tagger = Wd14Tagger(args.tagger)
    imgutils_tagger = {
        "wd-swinv2-tagger-v3": "SwinV2_v3",
        "wd-eva02-large-tagger-v3": "EVA02_Large",
    }

    crops = []
    worst_rating = 0.0
    for path in files:
        img = to_rgb(Image.open(path))
        ours = sorted(detector.detect(img), key=lambda b: -b.score)
        level = args.detector.rsplit("_", 1)[-1]
        version = args.detector.split("_")[2]
        ref = detect_person(img, level=level, version=version)
        print(f"{path.name}: {len(ours)} boxes (imgutils {len(ref)})")
        crops += [
            read_crop(img, *b.normalized(img.width, img.height))
            for b in select_crops(ours, img.width, img.height)
        ]
        if args.tagger in imgutils_tagger:
            r_ref, _g, _c = get_wd14_tags(path, model_name=imgutils_tagger[args.tagger])
            r_ours = tagger.run([img])[0].rating
            worst_rating = max(worst_rating, max(abs(r_ours[k] - r_ref[k]) for k in r_ref))
    if crops:
        feats = embedder.embed(crops)
        ref = ccip.ccip_batch_extract_features(crops)
        print("CCIP feature max |diff|:", float(np.abs(feats - ref).max()))
        print(
            "CCIP difference matrix max |diff|:",
            float(
                np.abs(embedder.differences(feats) - ccip.ccip_batch_differences(list(ref))).max()
            ),
        )
    print("WD14 rating max |diff|:", worst_rating)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# ADR 0001: Store raw tagger scores

**Status:** accepted

WD14 score rows are stored down to a low floor, separately from materialized visible tags.
Visible tags are rebuilt using the current general/character thresholds. This permits safe
threshold tuning without re-running a large ONNX inference pass. Storage is bounded per
image/category by `SCORE_STORE_LIMIT`.

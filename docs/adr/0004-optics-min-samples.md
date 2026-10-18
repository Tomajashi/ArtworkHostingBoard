# ADR 0004: OPTICS `min_samples=2`, not CCIP's published 5

**Status:** accepted

CCIP's `cluster.json` recommends OPTICS with `max_eps=0.1836, min_samples=5`. Measured on
the 12-image reference set from the dghs-imgutils docs (4 characters with 2–4 images each)
using the real `ccip-caformer-24-randaug-pruned` model:

| min_samples | labels | result |
| --- | --- | --- |
| 5 (published) | all noise | nothing reaches the inbox |
| 3 | one cluster | three characters lost |
| 2 | `[0,0,0,1,1,1,2,2,2,2,3,3]` | identical to the reference grouping, 100 % pure |

This app exists for the long tail of obscure characters, which by definition have few
images, so `CLUSTER_MIN_SAMPLES` defaults to 2. `CLUSTER_MIN_SIZE` / `INBOX_MIN_SIZE`
(default 3) still keep two-image coincidences out of the inbox; those crops stay in the
pool and join a cluster once a third appearance shows up. Larger libraries that want
fewer, purer clusters can raise it on the settings page. sklearn's OPTICS must be given
`max_eps` (its default "xi" extraction ignores `eps`), which an earlier version got wrong.

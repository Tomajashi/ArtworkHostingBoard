# Architecture

One Python image with two processes (API, worker) and PostgreSQL 16 + pgvector. The
React/Vite SPA is built into the API image and served from the same origin.

```text
                 NAS share (NFS / SMB / bind mount, read-only)
                               │ /library
   ┌───────────────────────────┴───────────────────────────┐
   │ worker (board worker)                                 │
   │  scan ── one read: sha256 + pHash + 256px thumb       │
   │    └─▶ tag job: WD14 → raw scores, tags, rating, 1280px preview, weak label
   │    └─▶ detect job: person boxes → CCIP embedding per crop (same decode)
   │           └─▶ assign (debounced): kNN vs named characters → confirmed / suggested
   │  periodic: cluster (OPTICS on CCIP differences) → weak-label merge → assign
   │  periodic: scan, stats; after scans / on demand: dedup, series, artist import
   │  on demand: export, calibrate
   └───────────────┬───────────────────────────────────────┘
                   │ jobs table (FOR UPDATE SKIP LOCKED), heartbeat
             PostgreSQL + pgvector (HNSW on detection embeddings)
                   │
   ┌───────────────┴───────────────────────────────────────┐
   │ app (uvicorn): REST API + SPA, migrations at startup  │
   │  search (booru grammar → SQL, keyset pagination)      │
   │  characters inbox / review / spot-check / calibration │
   │  thumbnails, crops (cached in /data), originals       │
   └───────────────────────────────────────────────────────┘
```

## Data ownership

- `images.sha256` is the identity; `image_paths` lists every place the content lives
  (soft-flagged `missing`, never deleted). `images.file_mtime` is denormalised for sorting.
- `image_scores` keeps raw WD14 scores; `image_tags` is the materialisation at the current
  thresholds. Changing a threshold re-materialises from scores without inference.
- `image_tags.status`: `confirmed` (searchable), `suggested` (review only), `rejected`
  (a human removed it; a tombstone that every writer respects).
- `detections` own a normalised box, a CCIP embedding, an optional cluster and character.
  Character tags on an image are derived from its detections by `sync_character_tags`
  after every change. WD14/imported character tags coexist with derived ones.
- `clusters`: `new` (inbox), `named` (a character's reference set; its centroid and
  confirmed crops drive kNN assignment), `ignored`.
- Human decisions are frozen: clustering only touches `unassigned` crops that are in no
  cluster; a full re-cluster only dissolves unnamed clusters.

## Duplicates

`images.dup_group` holds same-image groups and `images.variant_group` variant groups,
recomputed by the `dedup` job (`pipeline/dedup.py`): pHash candidates (Hamming distance ≤
`dedup_max_distance`) verified on the 256 px thumbnails, complete linkage for same-image
groups. Groups a human dismissed with "Not duplicates" are marked `dup_keep` and stay
dismissed. Finding the candidates and comparing the thumbnails runs in Rust on every
core (see "Native code" below). Byte-identical copies are simply
several `image_paths` rows of one image. Optional deletion (ADR 0006) moves files into
`<library>/.artwork-board-trash/` and flags the path `trashed`; an image whose every path is
trashed gets `trashed_at` and drops out of search until restored or the trash is emptied.

## Native code

Nearly all the heavy work was native before any Rust: ONNX Runtime runs the models, Pillow,
libvips and FFmpeg decode and resize, OpenSSL hashes, numpy and PostgreSQL do the maths.
`backend/native` (the `board_native` wheel, PyO3 + rayon, built in the image's `native`
stage) covers the three places where Python itself was the bottleneck:

| Job | In Python | In Rust |
| --- | --- | --- |
| `dedup`: pHash candidates | numpy per bucket + a Python union-find | one sorted pass per band |
| `dedup`: thumbnail verification | numpy, ~1 ms a pair, one core | every pair of a batch, all cores |
| `cluster`: OPTICS | scikit-learn, a Python loop over the points | the same algorithm, same labels |

`app/native.py` is the only importer. Each routine keeps its Python twin in place as the
reference and the fallback (no Rust toolchain, or `NATIVE_ACCEL=false`), and
`tests/test_native.py` holds the two to the same output: the bilinear resize is Pillow's
bit for bit, the cluster labels are scikit-learn's. `ONNX_THREADS` caps the Rust thread
pool as well.

## Series

`series` + `series_images` (ordered by `position`) group linked pictures: comic pages, a
multi-page post, a numbered set. The `series` job (`pipeline/series.py`, queued after scans
that found new files) looks only at folders that gained files since its last run and, inside
one folder, links pictures sharing a filename stem plus a page number (Pixiv `<id>_p0`,
gallery-dl `<tweet>_1`, `name 01`) or a gallery-dl sidecar post id plus `num`/`page`. Pages
sort by number, then mtime, then name. Camera/download names, dates and versions (`_v2`)
never count; a series needs two pictures. `detect_key` (a hash of folder + stem/post) lets
later runs extend a series instead of proposing it again. A picture is a member of at most
one series; pictures a human takes out stay as `removed` rows (a tombstone, like rejected
tags), a reordered series (`custom_order`) only gets new pages appended, and detection never
renames. Series are separate from duplicate groups, which hold versions of one picture.

## Matching rules

- Cluster: CCIP metric-head difference matrix, OPTICS(`max_eps`=calibrated 0.1836,
  `min_samples`=2), clusters smaller than `cluster_min_size` stay in the pool.
- Name suggestion: majority of weak labels (solo image, one detection, WD14 character
  score ≥ 0.85). Clusters dominated by the same weak label are merged, never auto-named.
- Assign: distance to each named centroid, refined by the median of the k nearest
  confirmed crops. ≤ `assign_confirm_diff` → confirmed, ≤ `assign_suggest_diff` →
  suggested, otherwise back to the pool. A tag the user rejected on that image is skipped.

## Runtime

- The API runs `alembic upgrade head` at startup under a Postgres advisory lock; the worker
  waits for the API to be healthy. SQLite (dev/tests) uses `create_all`.
- Models resolve under `/models/<key>/`; downloads only when `ALLOW_MODEL_DOWNLOAD=true`.
  The ONNX code paths match dghs-imgutils numerically (`backend/scripts/verify_models.py`).
- The worker writes a heartbeat (DB row + `/data/cache/worker.heartbeat`) every 30 s; the
  UI shows worker status and the container healthcheck uses the file.
- Scanning is polling (size + mtime) at `SCAN_INTERVAL_MINUTES`; see ADR 0005 for the
  NAS safety rails.
- Deleting from the UI (`pipeline/trash_jobs.py`): `POST /api/images/delete` and
  `POST /api/duplicates/resolve` refuse what they can without file access (409 while
  deleting is off or the library is read-only), hide the pictures (`images.trashed_at`)
  and queue a `delete` job; a worker loop of its own moves the files, also while the queue
  is paused. What it could not delete still has a live path and is un-hidden; the UI polls
  `GET /api/delete/jobs` and shows the problems. Restore and "Empty trash" still run in
  the request.
- Reverse search (`pipeline/saucenao.py`, opt-in): the API uploads the cached grid
  thumbnail to SauceNAO, stores the trimmed matches in `reverse_searches`, and keeps the
  user's one-time consent, the last quota and any cool-down (rate limit, Cloudflare
  refusal) in `settings_kv`. Unrated or too-explicit pictures and videos are never sent.
  A grid selection becomes one `saucenao` job per picture (capped at the searches left
  today), run by a worker loop of its own; a cool-down moves every queued search to its
  end, and switching the feature off cancels them. `source:found|none|searched` searches
  the results. Strong booru matches offer their artist, characters and series (Danbooru
  names, resolved through aliases and merges) as one-click manual tags; other sites only
  offer the author's display name, marked as such. Nothing is tagged automatically.

## Resource bounds

The scanner streams directory entries in batches of 500; inference batches are bounded by
`BATCH_IMAGES` / `EMBED_BATCH_SIZE`; clustering takes `CLUSTER_BATCH` crops per pass
(N×N matrix). Originals are path-checked against `LIBRARY_PATH` before serving; all
content routes require authentication unless `AUTH_MODE=none`.

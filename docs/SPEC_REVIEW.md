# Spec review: `anime-art-tagger-build-prompt.md` vs. the implementation

Review date 2026-10-18. Each row is a requirement from the build prompt, what the code did
before this review, and what it does now. **Verified** means exercised by a test, by the
real models on sample images, or in the running UI; anything not verified says so.

## Critical defects found (the pipeline could not have worked)

| # | Defect | Effect | Fix | Verified by |
| --- | --- | --- | --- | --- |
| 1 | `onnx_session()` used a list as a dict key | **every** ONNX model failed to load | provider tuple key, CUDA/OpenVINO provider options, thread caps | real models run |
| 2 | CCIP preprocessing normalised HWC data with CHW mean/std | every embed job crashed (`ValueError`) | CHW first, as `imgutils.metrics.ccip` | features match imgutils to 1e-5 |
| 3 | YOLO output decoded transposed | garbage person boxes | channels-first decode; imgsz from ONNX metadata | same boxes as imgutils on all samples; unit test |
| 4 | WD14 input stretched to square, not padded | lower tag accuracy | white square padding + bicubic (SmilingWolf reference) | rating scores identical to imgutils |
| 5 | Inference saw raw RGBA/palette/CMYK, no EXIF rotation | transparency became black; rotated photos | `to_rgb()` before every model (spec §4) | e2e run |
| 6 | Naming a cluster set `character_tag_id` but left detections `unassigned`; tag sync only reads confirmed/suggested | **naming a cluster tagged no images** | `apply_cluster_name()` confirms members and syncs image tags | API + UI test, real UI |
| 7 | kNN assignment never synced image tags; cosine path mixed distance and similarity | auto-assignments invisible / always rejected | sync after assignment; distance-only scoring | `test_new_images_are_matched…` |
| 8 | Detect never queued embed; embed never queued assign | new images never reached clustering | detect + embed in one pass; debounced assign | e2e run |
| 9 | Worker re-queued a full library scan **every second** | constant NAS load, scan interval ignored | interval measured from last finished scan | `test_scheduler_respects…` |
| 10 | OPTICS given `eps` (ignored by sklearn's xi) and `min_samples=5` | calibrated threshold unused; characters with < 5 images never clustered | `max_eps`, `min_samples=2` (ADR 0004) | reference set clustered 100 % pure |
| 11 | `onnxruntime-gpu==1.20.1` does not exist on PyPI | GPU image build failed | onnxruntime 1.22.0 everywhere, `[cuda,cudnn]` wheels | PyPI metadata; CPU 1.22 verified locally |
| 12 | No `.dockerignore`; CRLF entrypoint | build context included `.venv`/Windows `node_modules`; container fails on Windows checkouts | `.dockerignore`, `eol=lf`, CR strip in Dockerfile | — (no Docker on this machine; CI smoke test added) |
| 13 | `sync_character_tags` inserted duplicates when WD14 already had the tag | unique-constraint crash | merges with existing rows | test |
| 14 | Removing a tag deleted the row; re-tag deleted rejected WD14 rows | removed tags came back (spec §5 violation) | rejection tombstones everywhere | tests |
| 15 | `recluster?full=true` reset confirmed detections and un-named all clusters | destroyed human decisions (spec §6 violation) | only dissolves unnamed clusters' undecided crops | code review |

## Section-by-section

| Spec | Before | Now |
| --- | --- | --- |
| §1 library read-only | ok (`:ro`) | + `board doctor` warns if `/library` is writable |
| §2 TrueNAS / Proxmox, CPU baseline, optional GPU | compose only; GPU build broken | compose + NFS/SMB/GPU/Intel overlays, TrueNAS paste-in YAML, CUDA via pip wheels, OpenVINO (experimental) |
| §3 hybrid pipeline | broken (see above) | WD14 + detector + CCIP verified against imgutils |
| §3 seeding: weak label only for solo + 1 detection + WD char ≥ 0.85 | any WD char tag on the image | exactly as specified (`refresh_weak_label`) |
| §3 (a) suggest name by majority vote | WD tags of all member images | weak-label majority; WD fallback at half score |
| §3 (b) merge clusters with same weak label | missing | `merge_by_weak_label` (never auto-names) |
| §3 (c) weak labels improve matching | missing | borderline match + same weak label → *suggested* (never auto-confirmed) |
| §4 Postgres + pgvector **HNSW** | no HNSW index | HNSW (`vector_cosine_ops`) via model + migration 0002; similar-images uses it |
| §4 Postgres-backed queue, SKIP LOCKED | ok | + batch-failure release, prune history, heartbeat |
| §4 raw scores, thresholds at read time | thresholds baked at tag time | raw scores kept; changing a threshold re-materialises from stored scores (no inference) |
| §4 CCIP on per-character crops | ok in design | ok and working |
| §4 metric matches CCIP; pgvector ranking | metric head used | + `ccip_merge`-style centroids |
| §4 EXIF / white compositing / CMYK / bomb limits | only in scan | every inference stage |
| §4 React + Vite + TS, TanStack Query/Virtual, cursor pagination | offset pagination for all sorts but `id` | keyset for every sort; denormalised `file_mtime` index |
| §4 Tailwind | plain CSS | **still plain CSS** (deliberate; no functional gain from a rewrite) |
| §5 identity = sha256, paths soft-flagged | ok | + paths stored POSIX-normalised, partial scans scoped to their folder |
| §5 tags: aliases, implications, Danbooru snake_case | no canonicalisation; implications reversed | canonical names; `a→b` means searching `b` finds `a`; character→series parsed from `name_(series)` |
| §5 rejected persists | violated | tombstones respected by WD14, import, assignment, naming |
| §5 character tags derived from detections | broken | `sync_character_tags`, confirmed vs suggested mirrored |
| §6 inbox: sorted by size, crops, cohesion, suggestion, hide < N | whole-image thumbs, no size filter | crop thumbnails (cached), `inbox_min_size` filter |
| §6 name (autocomplete, series, aliases) | name only | autocomplete limited to characters, series, aliases |
| §6 merge | API only, lost names, didn't tag | UI "Same as…", name carried over, members confirmed |
| §6 split / reject crops | API only | cluster view with multi-select: new cluster, new named cluster, back to pool, not a character |
| §6 ignore | flag only | freezes undecided crops; restore |
| §6 bulk accept | API | UI with threshold |
| §6 human decisions are ground truth | violated by full recluster | fixed |
| §6 multi-character overlay, click to reassign, add missing | boxes not clickable, misaligned when letterboxed | clickable boxes, assign/accept/reject/ignore/undo/delete, draw a box |
| §6 incremental assignment, review queue (most ambiguous first) | assignment existed but never visible | works; Needs review tab |
| §6 thresholds calibrated from my data | missing | calibration job + histogram + one-click apply |
| §6 precision spot-check | missing | random sample per character with reshuffle and one-click removal |
| §7 booru syntax | `date:` crashed on Postgres, `folder:` never matched, `rating:safe` → 500 | all fixed; `people:`, `dup:`, `fav:`, g/s/q/e aliases added |
| §7 autocomplete with counts | prefix showed `TagCategory.character:` | fixed; category-scoped; aliases resolve to canonical names |
| §7 detail: tags by category, boxes, EXIF/path, similar, more by artist | partial | all; plus versions, prev/next, originals |
| §7 tag management, bulk add/remove, favorites, collections, saved searches | API partial, no UI; favourite could not be undone | Tags page (rename/merge/alias/implication/series), bulk bar, collections, saved searches |
| §7 safe mode toggle, default, blur | toggle only | hide or blur per browser, server default |
| §7 artist import: folder/filename regex, sidecars, XMP/EXIF/PNG, Pixiv `<id>_p0` | flat keys only; folder bulk-assign crashed | gallery-dl nested keys, PixivUtil2, Danbooru `tag_string_*`, Pixiv ids, regex rules UI |
| §8 scanner: periodic size+mtime, moves via sha256, corrupt files recorded | ok but unsafe on NAS | + unmounted-share guards, sentinel, NAS junk exclusion, one read per file, parallel reads, scan-time thumbnails |
| §8 workers: batching, concurrency, pause, progress, retry, throttle | progress/ETA thin | per-stage progress + throughput ETA, worker online status |
| §8 re-processing by model version | not exposed | "Re-run outdated" |
| §8 dedup: exact + near-duplicate (pHash) | exact pHash equality only | Hamming-distance grouping (multi-index hashing), "versions" in detail |
| §8 export via links into `/export` | could silently copy the whole library; arbitrary sidecar path | hardlink → symlink (with NAS host-path rewrite); copy opt-in; confined to `/export` |
| §8 no telemetry; offline `/models` | ok | + `board models download default`, `HF_HOME=/models/hf` |
| §9 compose works in TrueNAS "Install via YAML" | needs a local build | `deploy/truenas/docker-compose.yaml` with GHCR image + CI publishing |
| §9 env: PUID/PGID, AUTH_MODE, … | PGID change could fail; chown aborted on NFS | `EXTRA_GIDS`, non-fatal chown, readability checks |
| §9 healthchecks, non-root, GPU variant | worker had none | worker heartbeat healthcheck; cpu/cuda/openvino builds |
| §10 < 300 ms tag queries at 500k | not measured | not measured either (no 500k dataset here); keyset + indexes in place |
| §10 path-traversal-safe serving | ok | + all media routes now behind auth |
| §11 Phase 0 report | CLI existed | unchanged; **run it on your own library** (`board eval`) — the prompt asks to stop and look at it |
| §13 tests: pytest, Playwright, CI building images | pytest only | 119 pytest (incl. labelled cluster fixture), 3 Playwright flows, CI with Postgres compose smoke test + image publishing |
| §13 ADRs, LICENSES | 3 ADRs | + ADR 0004 (clustering), 0005 (NAS I/O); licences checked against model cards (detector is MIT, not AGPL) |

## Security fixes

- Thumbnails, crops and GIF originals were public in password mode → every content route
  requires auth (`AUTH_MODE=none` excepted).
- The example `SESSION_SECRET` was accepted as the signing key (forgeable cookies) →
  placeholders ignored, random key persisted in `/data/cache`.
- `proxy-header` trusted any client → `TRUSTED_PROXIES`.
- First-run password setup instead of an unusable `password` mode without a hash; login
  brake on failure; `COOKIE_SECURE`.

## Deliberate deviations requested later

- **Duplicate deletion** (spec §1 "input only", §8 "never auto-deleted"): added at the
  owner's request as an opt-in, manual, trash-based feature (ADR 0006). The library stays
  read-only unless `ALLOW_DELETE=true` and `LIBRARY_MODE=rw` are both set.

## Not done / not verifiable here

- **Docker images were not built on this machine** (no Docker). The CI workflow builds
  them and runs a Postgres + pgvector smoke test (migrations, HNSW, scan, search); check
  its first run.
- CUDA and OpenVINO images are untested on real GPUs.
- Postgres-specific SQL was verified by compiling every statement for the PostgreSQL
  dialect and by the CI smoke test, not by the local test suite (SQLite).
- Phase 5 (semantic search, VLM captions, outfit sub-labels) is optional and not started.
- Performance targets (§10) need a large real library to measure.

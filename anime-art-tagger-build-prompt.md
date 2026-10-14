# Build prompt: self-hosted anime artwork library with automatic character recognition

> Paste this into your coding agent (Claude Code or similar) at the root of an empty repo. Everything under "Assumptions" is editable. Sections 3–6 are the core design; ask before deviating from them.

---

## 1. Mission

Build a **self-hosted web app, shipped as Docker containers**, that indexes a large local library of anime/manga-style artwork and:

1. **Automatically finds the characters** that appear in every image (including images with several characters).
2. Lets me **name each discovered character once**; the app then **tags every image that character appears in**.
3. Lets me **browse and search like Pixiv / Danbooru / Immich**: by character, artist, series, and descriptive tags (actions, clothing, mood, etc.), with autocomplete and combinable queries.

The library folder is **input only**. The app never moves, renames or modifies the original files. All metadata lives in its own database.

## 2. Assumptions (edit before running)

- Single user or small household, on a LAN, optionally behind a reverse proxy.
- Library: 10k to 500k images (jpg, png, webp, gif, avif, bmp), arbitrary folder layout, many artists, some multi-character images, mixed content ratings.
- Runs on **TrueNAS SCALE (Docker/Compose custom app)** or a **Proxmox VM/LXC with Docker**. Library is a host path mounted **read-only**. Baseline is **CPU-only**; GPU (NVIDIA CUDA, or Intel via OpenVINO) is an optional speed-up, never a requirement.
- Characters are a mix of popular ones (known to Danbooru-trained taggers) and a long tail of obscure or recent ones (not known to any pretrained model).

## 3. Core idea: a hybrid pipeline

No single model solves this, so combine two complementary sources:

| Source | Strength | Weakness |
|---|---|---|
| **Pretrained tagger** (WD14 v3) | Names popular characters outright; also gives all descriptive tags (actions, clothing, hair, setting, count like `1girl`/`2girls`, content rating) | Fixed vocabulary: only tags with 600+ Danbooru training images, data cut off early 2024. Blind to obscure or new characters |
| **Detect, embed, cluster** (anime person detector + CCIP) | Finds *any* character without knowing its name; works per character, so multi-character images are handled naturally | Produces anonymous clusters that need a human to name them; imperfect on chibi, sketches, back views, heavy occlusion |

Pipeline per image:

```
scan file -> decode/normalize -> content hash + perceptual hash
   |-> (A) WD14 tagger -> general / character / rating tags with confidence
   |-> (B) person (and head) detector -> one crop per character
            -> CCIP embedding per crop -> stored as a "detection"
nightly / on demand: cluster unassigned detections -> "Characters inbox"
user names a cluster -> every member detection gets that character
new images later: nearest-named-character match -> auto-assign or suggest
```

**Seeding trick (important):** for detections where the image is clearly a solo character (one person detected, WD says `solo`, a WD character tag scores >= 0.85), treat the WD character tag as a *weak label*. Use these to (a) auto-suggest a name for each cluster by majority vote, (b) merge clusters that share the same weak label, and (c) improve matching. The user only confirms; they type names only for characters the tagger doesn't know.

## 4. Tools and libraries (verify versions and APIs before using; pin everything)

| Purpose | Choice | Notes |
|---|---|---|
| Language / API | **Python 3.12 + FastAPI**, SQLAlchemy 2, Alembic | ML ecosystem is Python; keep API and workers in one codebase |
| Database | **PostgreSQL 16 + pgvector** (HNSW index) | Concurrent workers, rich tag queries, vector search. Same pattern Immich uses |
| Job queue | **Postgres-backed** (`jobs` table with `SELECT ... FOR UPDATE SKIP LOCKED`, or `procrastinate`) | Avoids adding Redis |
| Inference runtime | **onnxruntime** (CPU default; GPU via build arg / `-cuda` image tag) | One runtime for all models |
| Tagger | **SmilingWolf `wd-eva02-large-tagger-v3`** (best accuracy) with **`wd-swinv2-tagger-v3`** as a lighter option, via ONNX | Apache-2.0. Output categories: general, character, rating. Start with thresholds ~0.35 general, ~0.85 character; store **raw scores**, apply thresholds at read time so they can be retuned without re-running |
| Character detection + identity | **`dghs-imgutils`** (deepghs): person / head / face detectors and **CCIP** (Contrastive Anime Character Image Pre-training) | CCIP compares anime characters and is **designed for single-character images**, so always run it on per-character crops, never on whole multi-character images. Check the CCIP model licence (OpenRAIL) and library licence. Verify exact function names (`ccip_*`, `imgutils.detect.*`) against current docs |
| Clustering | scikit-learn **HDBSCAN** or OPTICS (what imgutils' `ccip_clustering` uses) | Make the distance metric match how CCIP defines difference; verify that pgvector cosine/L2 ranks identically on a sample |
| Images | Pillow (+ pillow-heif/avif plugins), **pyvips** for thumbnails, `imagehash` for pHash | Honour EXIF orientation; composite transparent PNGs on **white** before inference; handle CMYK/palette; set safe decompression-bomb limits |
| Frontend | **React + Vite + TypeScript**, TanStack Query, TanStack Virtual (virtualized masonry/grid), Tailwind | Must stay smooth with 100k+ images (cursor pagination, no offset pagination) |
| Optional, later | SigLIP-type image/text embeddings for "search by description"; local VLM captioning (e.g. Florence-2) as an opt-in plugin | Only after Phases 1–3 are solid |

## 5. Data model (sketch; refine as needed)

- **images**: id, sha256 (**identity**), phash, width, height, format, size, added_at, rating scores. **Identity is content hash, not path**, so tags survive renames and moves.
- **image_paths**: image_id, path, mtime, last_seen (one image may exist at several paths; missing files are soft-flagged, never silently deleted).
- **tags**: id, name (canonical, Danbooru-style snake_case), category enum (`general | character | series | artist | meta | custom`), aliases (e.g. JP/EN names), implications (character -> series).
- **image_tags**: image_id, tag_id, `source` (`wd14 | cluster | knn | manual | import`), `confidence`, `status` (`confirmed | suggested | rejected`). **Rejected must persist** so a removed tag is never re-applied.
- **detections**: id, image_id, bbox, detector_score, **embedding vector**, cluster_id, character_tag_id (nullable), status (`unassigned | suggested | confirmed | rejected | ignored`).
- **clusters**: id, size, cohesion score, suggested_name (from weak-label vote), state (`new | named | ignored`).
- **jobs**: type, payload, status, attempts, error, timestamps. Everything resumable and idempotent.
- Character tags on an image are **derived from its detections** (a detection assigned to X => image has tag X), so unassigning or correcting a detection fixes the image tags automatically.

## 6. The character workflow (the heart of the app; build the UX carefully)

**Characters inbox:** clusters sorted by size, each showing a grid of crop thumbnails, image count, cohesion score and the auto-suggested name. Hide clusters smaller than N (default 3). Actions per cluster:

- **Name**: autocomplete against existing tags, or create a new character (with optional series and aliases)
- **Merge** into another cluster/character (same character, different outfit or art style)
- **Split / reject crops**: select crops that don't belong, move them to a new cluster or mark "not a character / false detection"
- **Ignore** the cluster (extras, mobs, non-characters)
- Bulk-accept all high-confidence suggestions

**Rules:**
- **Human decisions are ground truth.** Re-clustering only touches unassigned/unconfirmed detections and must never undo a confirmed assignment.
- **Multi-character images:** every detection is assigned independently. The image viewer overlays the boxes; clicking a box lets me reassign it or add a missing character manually.
- **Incremental assignment for new images:** compare each new detection to named characters (centroid plus kNN vote). Above a high threshold -> `confirmed` with source `knn`; in a middle band -> `suggested` (shown in a "needs review" queue, most ambiguous first); below -> back to the unassigned pool. Thresholds are calibrated from my own confirmed data and adjustable in settings.
- Images with no detected person skip the character pipeline but still get WD tags.
- Show a **precision spot-check** view per character (random sample of its images) so I can verify quality.

## 7. Browse and search

- Booru-style query syntax with autocomplete and counts: `rem blue_hair -solo`, `character:rem artist:foo`, `series:re_zero`, OR groups `(smile or laughing)`, `characters:>=2`, `rating:safe`, `folder:...`, `date:...`, `size:...`, `sort:newest|oldest|random|random_seed`.
- Tag aliases and implications respected in search (searching a series includes its characters).
- Grid with infinite scroll; detail view with tags grouped by category, character boxes, EXIF/path info, "visually similar" (embedding kNN), "more by this artist".
- Tag management: rename/merge/alias tags, bulk add/remove on selection, favorites, collections, saved searches.
- **Content-rating filter** (from WD rating tags): global safe-mode toggle, configurable default, blur option.
- **Artist tags** have no good pretrained source, so import them: configurable folder/filename regex rules; sidecar `.json` metadata from gallery-dl / PixivUtil2 style downloaders; embedded XMP/EXIF/PNG text chunks; Pixiv-style filenames (`<id>_p0`). Otherwise manual with bulk assign by folder.
- **Descriptions / actions:** WD general tags cover most of this (`holding_sword`, `sitting`, `smile`). Free-text captions and semantic search are a later phase.

## 8. Backend behaviour

- **Scanner:** initial full scan, then periodic rescans using size+mtime (inotify is unreliable on network filesystems, so don't depend on it). Detect moves/renames via sha256. Skip unreadable/corrupt files, record the error.
- **Workers:** separate process from the API (same image, different command). Batch inference, configurable concurrency, pause/resume, per-stage progress, retry with backoff. Throttle so the NAS stays responsive.
- **Re-processing:** store model name+version per result so upgrading a model can re-run only affected stages.
- **Dedup:** exact (sha256) plus near-duplicate grouping (pHash) shown as collapsible "versions", never auto-deleted.
- **Optional export:** generate a virtual folder tree (symlinks/hardlinks) per character into a writable `/export` mount for people who still want folders.
- REST API with OpenAPI docs. No telemetry; no outbound network except model download (support a pre-seeded offline `/models` volume).

## 9. Deployment

- Images: `app` (API + built frontend), `worker` (same image), `postgres` (pgvector). Provide `docker-compose.yml` that also works pasted into TrueNAS SCALE "Install via YAML" (host-path volumes, no Docker-socket tricks).
- Volumes: `/library` (**read-only**), `/data` (thumbnails, cache), `/models`, Postgres data, optional `/export`.
- Env: `PUID`/`PGID` (default 568 for TrueNAS), `TZ`, `DATABASE_URL`, `AUTH_MODE=none|password|proxy-header`, `TAGGER_MODEL`, thresholds, concurrency, `USE_GPU`.
- Multi-stage Dockerfile, healthchecks, non-root, CPU image by default plus a GPU variant. Document the TrueNAS dataset permissions and the Proxmox (LXC/VM, GPU passthrough) options in the README.

## 10. Non-functional targets

- Grid scrolls smoothly at 100k+ images; common tag queries return in < 300 ms at 500k images (index accordingly; denormalize counts).
- Indexing is resumable after a restart at any point; a 100k-image first run may take hours on CPU, so progress/ETA must be visible.
- Memory-bounded: stream images, never load the library into RAM; cap embedding batch sizes.
- Path-traversal-safe file serving; thumbnails served from `/data`, originals streamed read-only.

## 11. Phases (each ends in something demoable with acceptance checks)

**Phase 0: Validate the core hypothesis (do this first, before any UI).** A CLI script on a ~500-image sample from my library: run WD tagging, person detection, CCIP embedding and clustering; output an HTML report of clusters. Measure and report: detector recall on multi-character images, cluster purity (spot-check), how many characters the WD tagger names correctly, and a recommended CCIP distance/cluster threshold. **Stop and show me the report** before continuing; the design above may need adjusting based on the numbers.

**Phase 1: Library + tagging.** Scanner, thumbnails, grid, image detail, WD14 tagging, tag search with autocomplete, rating filter, job dashboard, Docker deployment.

**Phase 2: Characters.** Detection storage, clustering job, Characters inbox with name/merge/split/ignore, tag propagation, multi-character viewer overlay.

**Phase 3: Continuous learning.** Incremental assignment, review queue, calibrated thresholds, weak-label name suggestions, precision spot-checks.

**Phase 4: Metadata and polish.** Artist/series import rules, aliases/implications, near-duplicate grouping, collections/saved searches, export, auth modes.

**Phase 5 (optional).** Semantic search (SigLIP-type embeddings), VLM captions, outfit sub-labels per character.

## 12. Known risks (design for them, don't hide them)

- CCIP degrades on chibi, rough sketches, monochrome, back views, tiny or cropped figures, and crowded scenes. Keep a visible "needs review" path; never silently auto-apply low-confidence tags.
- One character in several art styles/outfits may split into multiple clusters; merging must be cheap.
- WD character tags follow Danbooru naming (`name_(series)`); parse the parenthetical into a series tag, but let me edit.
- Model and library licences (WD14: Apache-2.0; CCIP: OpenRAIL; check `dghs-imgutils`). Record them in `docs/LICENSES.md`.
- Library APIs change: **read the current docs and verify function signatures** rather than trusting this prompt's names.

## 13. How to work

1. Before writing code, reply with a short plan: architecture, repo layout, anything in this prompt you think is wrong or risky, and any questions that would change the design. Then start Phase 0.
2. Work in **vertical slices**; commit often with clear messages; keep `main` runnable.
3. Tests: pytest for pipeline logic (including a small labelled fixture set for cluster/assign behaviour), Playwright for the key UI flows (name a cluster, merge, search), CI that builds the Docker images.
4. Record significant decisions as short ADRs in `docs/adr/`.
5. Deliverables: working repo, `docker-compose.yml`, `.env.example`, README (install on TrueNAS and Proxmox, first-run walkthrough, tuning thresholds), `docs/ARCHITECTURE.md`, the Phase 0 evaluation script and report.
6. Prefer boring, well-supported components over clever ones; if a requirement can be met by an existing library, use it and say so.

**Prior art to check first (reuse ideas, don't reinvent):** Hydrus Network, Szurubooru, Monbooru (self-hosted booru with WD14 auto-tagging), TagStudio, Immich (architecture and external-library handling). None of these cluster unknown anime characters for naming; that workflow is this project's differentiator.

# Architecture

Artwork Hosting Board is a single Python application image with separate API and worker
processes. PostgreSQL 16 with pgvector stores metadata, tag relations, durable jobs and
character embeddings. The React/Vite single-page app is built into the API image and served
from the same origin; model files, thumbnails and the external library are mounted separately.

```text
read-only library -> API scan request -> images / image_paths -> jobs table
                                               |                 |
                                               |                 +-> worker processes
                                               |                    WD14 -> tag scores/tags
                                               |                    detector -> detections
                                               |                    CCIP -> embeddings
                                               |                    cluster/assign -> character tags
                                               +-> REST search -> React gallery
```

## Data ownership and flow

- `images.sha256` is the content identity. `image_paths` is an appendable, soft-missing list
  so moves and duplicate paths do not invalidate tags.
- Tag scores are retained separately from visible `image_tags`. Raising or lowering
  thresholds can therefore be done without re-running the tagger.
- Detections own normalized `x,y,w,h` boxes and embeddings. A box is independently assigned
  to a character; image-level character tags are synchronized from those assignments.
- Confirmed/ignored human decisions are frozen against routine clustering. Naming a cluster
  propagates its character to member detections and queues incremental assignment.
- Jobs are durable and deduplicated in PostgreSQL. `FOR UPDATE SKIP LOCKED` allows multiple
  workers without a broker; retry backoff and stale-job reaping cover process restarts.

## Runtime

- `board init-db` is a convenience for fresh installations; schema changes are versioned
  through Alembic under `backend/migrations`.
- `board scan` indexes paths only. The worker runs inference and writes thumbnail derivatives
  to `/data`; it never writes to `/library`.
- Model files are resolved under `/models/<key>`. Downloads are only attempted when
  `ALLOW_MODEL_DOWNLOAD=true`. `board models download all` can pre-seed an offline volume.
- The default detector and CCIP paths consume ONNX files directly. Backends can be switched
  to compatible local implementations using environment settings.
- SQLite supports local development and tests, but vector similarity and production queue
  concurrency are intended for PostgreSQL/pgvector.

## Resource boundaries

The scanner streams filesystem paths in batches. Inference stages batch only bounded image
sets (`BATCH_IMAGES`, `EMBED_BATCH_SIZE`); the evaluation CLI caps its input at the requested
sample size. Original media is path-checked against `LIBRARY_PATH` before serving. Thumbnails
are generated separately and served by image ID.

## Known limitations

- Phase 0 metrics are meaningful only for the user's own representative library and labels.
  The CLI report explicitly marks unmeasured values and uses model calibration when labeled
  same/different pairs are unavailable; it is not a substitute for human spot-checking.
- SQLite local mode does not provide pgvector similarity search. Use PostgreSQL for production.
- Near-duplicate grouping currently uses exact pHash groups; it does not delete or rewrite
  any media.
- Semantic text/image search and VLM captions remain outside the required phases.

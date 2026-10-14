# Artwork Hosting Board

A self-hosted artwork library for anime/manga-style images. It indexes a read-only library,
applies WD14 tags, detects individual people, embeds crops with CCIP, and presents unknown
character clusters for human review. Originals are never moved or modified.

## Quick start: Docker Compose

1. Copy `.env.example` to `.env`. Set a unique `POSTGRES_PASSWORD` and a long random
   `SESSION_SECRET`; set `LIBRARY_HOST_PATH` to your image library. `AUTH_MODE=none` is
   suitable only on a trusted LAN. For password mode, run `docker compose run --rm app board
   passwd` and paste its output into `PASSWORD_HASH`.
2. Ensure `/data`, `/models`, and optional `/export` host directories are writable by
   `PUID:PGID` (defaults to TrueNAS UID/GID `568:568`). The library mount is read-only.
3. Run `docker compose up --build -d`. Open `http://localhost:8000`; API docs are at
   `/docs`. The app initializes a new schema on first boot.
4. From the Processing tab select **Scan library**. The worker queues and runs tag,
   detection and embedding stages separately. Initial CPU inference can take hours.

The model cache can be prefilled with `docker compose run --rm app board models download all`.
For offline use, copy the required registry files into `/models/<model-key>/`, set
`ALLOW_MODEL_DOWNLOAD=false`, then start the services. Large WD14/CCIP checkpoints require
significant disk space.

## TrueNAS SCALE

- Create datasets for the original library, app data, models, database and (optionally)
  exports. Give the `/data`, `/models`, `/export` datasets ownership matching configured
  `PUID`/`PGID`; do not grant the app write access to the library dataset.
- In the custom Compose/YAML app form, set `LIBRARY_HOST_PATH` to the dataset path and retain
  `:ro` on `/library`. Persist `postgres_data` and host-mounted app data/model folders.
- If your NAS uses a different application UID/GID, set `PUID` and `PGID` in `.env`.
- A GPU is optional; start with CPU, validate results, then select a compatible GPU image
  and runtime configuration for your hardware.

## Proxmox

For a VM, install Docker Compose in a supported Linux guest and follow Quick start. For an
LXC, use an unprivileged container only after mapping the host dataset's UID/GID into the
container; a VM is the simpler/supported path for GPU passthrough. Mount the image dataset
read-only inside the guest/container, then set `LIBRARY_HOST_PATH` to that mount.

## Local development

Requirements: Python 3.12, Node.js 20+, and npm. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
Copy-Item .env.example backend\.env
# Edit backend\.env: use sqlite:///./board-dev.db and absolute local LIBRARY_PATH/DATA_PATH/MODELS_PATH.
Push-Location frontend
npm ci
npm run build
Pop-Location
Push-Location backend
..\.venv\Scripts\python.exe -m alembic upgrade head
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
Pop-Location
```

In another terminal in `backend`, start `..\.venv\Scripts\python.exe -m app.cli worker`.
SQLite is intended for local development only; use PostgreSQL/pgvector for similarity search
and concurrent workers.

## Operator commands

The installed `board` command and Python module expose the same CLI:

```text
board init-db
board scan [--root PATH]
board worker [--type tag] [--concurrency N]
board run-once
board backfill [--stage tag] [--stage detect] [--stage embed]
board stats
board export [--sidecars PATH]
board duplicates
board models list|download|remove
board rules apply
board eval --limit 500 --out eval-report.html [--labels labels.csv]
```

Phase 0 accepts a CSV with `image_id,kind,name` and optional normalized `x,y,w,h` columns.
Use one `kind=character` row per labeled character per image. Bboxes enable IoU-based
detector recall and match WD labels to detection crops; labels without boxes only support
count-based multi-character recall. `board eval` runs real models and writes a self-contained
HTML report. Review the report and spot-check clusters before relying on its suggested
threshold; no representative user library/ground-truth labels are included in this repo.

## Search and review

- Booru-style queries combine tags, fields, negation and OR groups; autocomplete is available
  while typing. The gallery uses cursor pagination.
- The Characters view lets you name or ignore new clusters; naming propagates the character
  tag. Detail view shows normalized detection overlays and allows favorite/tag edits.
- Processing controls scan, backfill, cluster, export and queue pause/resume. The worker is
  a separate process, so start it through Compose or `board worker`.
- Safe mode filters at the configured rating ceiling; it does not classify content beyond
  the WD14 rating scores.

## Configuration and API

Every `Settings` field is listed in `.env.example`. `/api/config` is public for frontend
bootstrap; other API routes are protected according to `AUTH_MODE`. `proxy-header` trusts
the configured header and must only be used behind a reverse proxy that strips client-supplied
values and sets the header itself. No analytics are sent. The only intended outbound
connections are model downloads from Hugging Face when enabled.

Alembic migrations are under `backend/migrations`; the OpenAPI page is `/docs`. Architecture,
model-license notes, and design decisions are in `docs/`.

## Development checks

```powershell
Push-Location backend
..\.venv\Scripts\python.exe -m pytest tests -q
..\.venv\Scripts\python.exe -m ruff check app tests
Pop-Location
Push-Location frontend
npm run build
Pop-Location
```

The API tests run against SQLite and do not download models. End-to-end browser tests and
Docker image builds require Playwright/Docker respectively and are not part of the local
pytest suite.

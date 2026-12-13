# Artwork Hosting Board

A self-hosted library for anime/manga-style artwork. It indexes a **read-only** folder
(typically on a NAS), tags every image with WD14, finds every person in every image,
groups unknown characters with CCIP so you can **name each character once**, and lets you
browse and search booru-style. Originals are never moved or modified.

- **Characters**: person detector → CCIP embedding per crop → clusters in an inbox. Name a
  cluster once and every image it is in gets the tag; new images are matched
  automatically (high confidence) or queued for review (middle band). Merge, split,
  reject and ignore are one click. Corrections are never undone by re-clustering.
- **Search**: `rem blue_hair -solo`, `character:rem artist:foo`, `series:re:zero`,
  `(smile or laughing)`, `characters:>=2`, `rating:safe`, `folder:pixiv/2024`,
  `date:>2024-01-01`, `size:>1920x1080`, `sort:random` — with autocomplete.
- **Metadata**: artists from folder rules, gallery-dl / PixivUtil2 / booru sidecars,
  PNG/EXIF fields and Pixiv filenames; aliases, implications, collections, saved
  searches, safe mode (hide or blur).
- **Duplicates**: byte-identical copies and near-identical versions side by side, with a
  recommended keeper.
- **Deleting** (off by default; the library stays read-only unless you enable it): remove
  duplicates or any selected artwork from the NAS, either to a restorable trash folder on
  the share or permanently.
- **Videos**: a second library for anime videos, tagged and searched for characters
  from frames sampled across each one, playable in the browser with a jump-to-scene strip
  of the people found.
- **Library settings**: change the NAS share from the Settings page (applied by a helper
  script that test-mounts it first), choose which folders to index, show each file's path
  as your PC sees it, and serve the board under any URL or reverse-proxy sub-path.
- **Built for NAS libraries**: NFS/SMB mounts handled by Docker, one read per file while
  scanning, guards against unmounted shares, CPU caps, CPU-only by default with optional
  NVIDIA/Intel acceleration.

## Install

**→ [docs/DOCKER_SETUP.md](docs/DOCKER_SETUP.md)** — full guide: TrueNAS SCALE, Synology,
Unraid, Proxmox, Docker Desktop, NFS/SMB, GPUs, reverse proxy, backups, troubleshooting.

Ready-made: **TrueNAS SCALE** — paste [`deploy/truenas/docker-compose.yaml`](deploy/truenas/docker-compose.yaml)
into *Apps → Install via YAML*; **Proxmox** or any Linux box with Docker —
[`deploy/proxmox/`](deploy/proxmox/README.md). Open the page, choose a password, and the board
asks **where your pictures are** (SMB share, NFS export, or a folder on the server), mounts the
location itself and starts even while the NAS is off. Settings → **Phone app** installs it on
Android.

The short version on a Linux host where the art is at `/mnt/art`:

```bash
git clone https://github.com/Tomajashi/ArtworkHostingBoard.git && cd ArtworkHostingBoard
cp .env.example .env     # set POSTGRES_PASSWORD, LIBRARY_HOST_PATH=/mnt/art, PUID/PGID
mkdir -p data models export postgres && sudo chown -R "$(grep ^PUID .env | cut -d= -f2):$(grep ^PGID .env | cut -d= -f2)" data models export
docker compose up -d --build
docker compose exec worker board doctor     # checks mounts, permissions, models
```

Open `http://<host>:8000`, enter the one-time setup code logged by `docker compose logs app` and choose a password, then **Processing → Scan library now**.

Library on another machine? Add `-f docker-compose.managed.yml` and pick the share on the setup
screen (or let Docker mount it with `-f docker-compose.nfs.yml` / `-f docker-compose.smb.yml`;
see the guide). NVIDIA GPU: add `-f docker-compose.gpu.yml`.

## First run

1. **Scan.** Files are hashed (content identity: renames and moves keep their tags) and
   appear in the grid immediately. Tagging and detection follow in the background;
   Processing shows progress and an ETA per stage. Models (~1.5 GB) download on first use.
2. **Evaluate (recommended).** `docker compose exec worker board eval --limit 500 --out
   /data/eval-report.html` writes an HTML report on a sample of *your* library: detector
   recall on group images, cluster purity, which characters WD14 already knows, and a
   suggested distance threshold. Look at it before tuning anything.
3. **Name characters.** Characters → Inbox. Clusters with a confident WD14 name show it as
   a suggestion; *Accept* or type your own. Use **Same as…** to merge an outfit variant into
   a character you already named; open a cluster to split out wrong crops.
4. **Review.** Characters → Needs review lists uncertain matches of new images, most
   ambiguous first. Each character page has a random **spot-check** to estimate precision.
5. **Calibrate.** After a few characters are named, Settings → *Calibrate from my data*
   derives the auto-confirm / suggest thresholds from your own confirmed crops.

## Tuning thresholds

| Setting | Default | Meaning |
| --- | --- | --- |
| `general_threshold` / `character_threshold` | 0.35 / 0.85 | WD14 tag cut-offs. Raw scores are stored, so changing these re-applies tags in the background without re-running the model. |
| `assign_confirm_diff` | 0.14 | CCIP difference at or below which a new crop is auto-assigned. CCIP's own same-character threshold is 0.1785; lower = stricter. |
| `assign_suggest_diff` | 0.22 | Up to this difference the match goes to *Needs review*. |
| `cluster_min_samples` / `cluster_min_size` / `inbox_min_size` | 2 / 3 / 3 | Clustering granularity and the smallest cluster shown ([ADR 0004](docs/adr/0004-optics-min-samples.md)). |
| `weak_label_min_sim` | 0.85 | WD14 character score needed (on solo images) to seed a name suggestion. |

All of these are on the Settings page and apply without a restart.

## Development

Requirements: Python 3.12, Node 22.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
cd frontend; npm ci; npm run build; cd ..          # builds into backend/static
cd backend
$env:DATABASE_URL="sqlite:///./dev.db"; $env:LIBRARY_PATH="D:\art"; $env:DATA_PATH=".\data"; $env:MODELS_PATH=".\models"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload     # API + UI on :8000
..\.venv\Scripts\python.exe -m app.cli worker                    # second terminal
```

`npm run dev` in `frontend/` serves the UI with hot reload and proxies the API to :8000.
SQLite is for development; similarity search and concurrent workers need PostgreSQL.

Duplicate grouping and clustering have Rust versions (`backend/native`, built into the
Docker image). A local checkout runs their Python twins unless you build the module:
`pip install maturin==1.7.8`, then `maturin develop --release -m backend/native/Cargo.toml`
(needs [rustup](https://rustup.rs); details in `backend/native/README.md`).

Checks (same as CI):

```bash
cd backend && ruff check app tests && pytest -q
cd frontend && npm run build && npm run test:e2e
python backend/scripts/verify_models.py --images <dir>   # needs `pip install -e backend[imgutils]`
```

## Operator CLI

```text
board doctor                 mounts, permissions, read speed, DB, models, GPU providers
board scan [--root PATH]     index the library
board worker                 run the queue (the worker container)
board backfill --stage tag   queue missing stages
board models download default|all|<key>
board eval --limit 500       Phase 0 report
board export --by character,artist
board duplicates --regroup
board passwd                 print a PASSWORD_HASH line
board migrate                apply DB migrations
```

## Documentation

- [docs/DOCKER_SETUP.md](docs/DOCKER_SETUP.md) — installation and NAS guide
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components and data flow
- [docs/SPEC_REVIEW.md](docs/SPEC_REVIEW.md) — build prompt vs. implementation
- [docs/adr/](docs/adr/) — design decisions · [docs/LICENSES.md](docs/LICENSES.md) — model licences

No telemetry. The only outbound connections are model downloads from Hugging Face
(`ALLOW_MODEL_DOWNLOAD=false` disables them) and, only if you switch it on in Settings →
Reverse search, SauceNAO searches you start yourself: each uploads that picture's 256 px
thumbnail to saucenao.com (needs `SAUCENAO_API_KEY`; pictures rated above `sensitive` are
never sent).

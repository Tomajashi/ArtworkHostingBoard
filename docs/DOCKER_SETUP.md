# Docker setup guide (with a NAS)

This guide gets Artwork Hosting Board running in Docker with your art living on a NAS.
It covers the two common layouts, every way of reaching the NAS, GPUs, and day-2 tasks.

- [0. The short way: install, open the page, answer the setup](#0-the-short-way)
- [1. What runs](#1-what-runs)
- [2. Pick a layout](#2-pick-a-layout)
- [3. Quick start (any Linux host)](#3-quick-start-any-linux-host)
- [4. Connecting the library on a NAS](#4-connecting-the-library-on-a-nas)
- [5. Platform recipes](#5-platform-recipes): TrueNAS SCALE · Synology · Unraid · Proxmox · Windows/macOS
- [6. GPU acceleration](#6-gpu-acceleration)
- [7. Reverse proxy and login](#7-reverse-proxy-and-login)
- [7b. Phone app (HTTPS)](#7b-phone-app-https)
- [8. Keeping the NAS responsive](#8-keeping-the-nas-responsive)
- [9. Operations: updates, backups, offline models](#9-operations)
- [9b. Deleting artwork and duplicates](#9b-deleting-artwork-and-duplicates)
- [10. Troubleshooting](#10-troubleshooting)

---

## 0. The short way

Ready-made files for the two common homes:

- **TrueNAS SCALE**: paste [`deploy/truenas/docker-compose.yaml`](../deploy/truenas/docker-compose.yaml)
  into *Apps → Install via YAML* (see [section 5](#truenas-scale-2410-electric-eel-or-newer)).
- **Proxmox** (a Debian VM with Docker) or any Linux box:
  [`deploy/proxmox/`](../deploy/proxmox/README.md) — `cp .env.example .env`, set the database
  password, `docker compose up -d`.

Then open the page, choose a password, and answer **Where are your pictures?**: an SMB share, an
NFS export, a folder on the server, or what Docker already mounts at `/library`. **Test** shows
what is inside before you save. The board mounts the location itself and keeps it mounted
([4.0](#40-let-the-board-mount-it-recommended)), so it starts and stays usable while the NAS is
off. Settings → Library changes it later; Settings → Phone app sets up the Android app
([7b](#7b-phone-app-https)).

The rest of this guide is the long way: every setting, layout and platform.

## 1. What runs

| Container | Image | Job |
| --- | --- | --- |
| `db` | `pgvector/pgvector:0.8.0-pg16` | PostgreSQL + pgvector: metadata, job queue, embeddings |
| `app` | this repo (`ACCEL=cpu/cuda/openvino`) | Web UI + REST API on port 8000, runs DB migrations |
| `worker` | same image, `board worker` | Scans the library, runs WD14 / person detection / CCIP, clusters |

Volumes (host path → container path):

| Host (`.env`) | Container | Access | Where to put it |
| --- | --- | --- | --- |
| `LIBRARY_HOST_PATH` (or an NFS/SMB volume) | `/library` | **read-only** | your NAS share |
| `DATA_HOST_PATH` | `/data` | read-write | local disk/SSD (thumbnails, crops, cache) |
| `MODELS_HOST_PATH` | `/models` | read-write | anywhere; ~1.5 GB with default models |
| `EXPORT_HOST_PATH` | `/export` | read-write | optional folder-per-character export |
| `POSTGRES_HOST_PATH` | `/var/lib/postgresql/data` | read-write | **local disk only** — never SMB |

The app never writes to `/library`. Sizing for the default models on CPU: 4 cores and
8 GB RAM is comfortable (the EVA02 tagger alone uses ~3 GB). `/data` needs roughly
70–200 KB per image (256 px grid thumbnail + 1280 px preview) plus ~10 KB per detected
person, i.e. about 10–20 GB per 100k images.

## 2. Pick a layout

**A. Docker runs on the NAS itself** (TrueNAS SCALE, Synology DSM 7.2+, Unraid, QNAP).
The art is a local folder to Docker: use a plain bind mount (`LIBRARY_HOST_PATH`). Fastest
and simplest. The NAS CPU does the inference, so see [section 8](#8-keeping-the-nas-responsive).

**B. Docker runs on another machine** (a Proxmox VM, a mini PC, a desktop with a GPU).
The art is reached over the network with **NFS** (recommended for Linux hosts) or
**SMB/CIFS** (works everywhere, including Docker Desktop on Windows/macOS). The compose
overlay files make Docker mount the share itself, so no `/etc/fstab` editing is needed.

## 3. Quick start (any Linux host)

```bash
# 1. Docker Engine + compose plugin (Debian/Ubuntu)
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"   # log out and back in

# 2. Get the app
git clone https://github.com/Tomajashi/ArtworkHostingBoard.git
cd ArtworkHostingBoard
cp .env.example .env
```

Edit `.env` — the minimum:

```ini
POSTGRES_PASSWORD=pick-a-long-random-string
LIBRARY_HOST_PATH=/path/to/your/art      # layout A; for layout B see section 4
PUID=1000                                # a user that can READ the art
PGID=1000
TZ=Europe/Berlin
```

Find the right `PUID`/`PGID`: run `ls -ln /path/to/your/art` and use the numeric owner,
or `id someuser` for a user that can read it. The container joins extra groups listed in
`EXTRA_GIDS` (e.g. the NAS "media" group) if the files are group-readable only.

```bash
# 3. Create the writable folders with the right owner, then start
mkdir -p data models export postgres
sudo chown -R 1000:1000 data models export     # = PUID:PGID
docker compose up -d --build                   # first build takes a few minutes

# 4. Check everything can see the library before indexing
docker compose exec worker board doctor
```

`board doctor` prints the uid/gid in use, whether `/library` is readable (and warns if it
is writable), a read-speed test, writable volumes, database and model status. Fix every
item under `problems` first.

5. Open `http://<host>:8000`. With the default `AUTH_MODE=password` the first visit asks
   for the one-time setup code (`docker compose logs app | grep "FIRST-RUN SETUP CODE"`) and
   lets you choose a password. (Prefer to set it up front? `docker compose run --rm app
   board passwd` prints a `PASSWORD_HASH=` line for `.env`.)
6. **Processing → Scan library now.** The grid fills as soon as files are hashed
   (thumbnails are made during the scan). Tagging and detection follow in the background;
   the Processing page shows per-stage progress and an ETA. The first job downloads the
   models (~1.5 GB) from Hugging Face unless you pre-seeded them ([section 9](#9-operations)).
7. When crops have been clustered, **Characters → Inbox** shows groups to name. Name a
   cluster once and every image it appears in is tagged.

Prefer a prebuilt image over building? Set `APP_IMAGE=ghcr.io/tomajashi/artworkhostingboard:latest`
in `.env` and run `docker compose pull && docker compose up -d` (images are published by
the CI workflow on every push to `main`; `:latest-cuda` and `:latest-openvino` variants too).

## 4. Connecting the library on a NAS

### 4.0 Let the board mount it (recommended)

With [`docker-compose.managed.yml`](../docker-compose.managed.yml) (already part of the files
in `deploy/`), a small keeper process in the app and worker containers mounts the library from
the location chosen on the setup screen:

```bash
docker compose -f docker-compose.yml -f docker-compose.managed.yml up -d
# or COMPOSE_FILE=docker-compose.yml:docker-compose.managed.yml in .env
```

- The containers **always start**, also while the NAS is off. A banner says *NAS offline*;
  settings and cached thumbnails work, full-size pictures answer "NAS offline", and scans and
  tagging wait instead of treating the pictures as deleted. The keeper checks the share every
  20 s and mounts it again on its own when the NAS returns (retrying after 20 s, growing to 2 min).
- **Setup screen** after the first password, and **Settings → Library** later: SMB (address,
  share and folder, user, password, version), NFS (address, export, version), *Folder on this
  server* (a folder browser over `HOST_BROWSE_PATH`, bound read-only at `/host`), or *Already
  mounted by Docker*. **Test** trial-mounts and explains failures in words ("wrong user or
  password", "share not found", "NAS not reachable").
- The password is stored in the data volume (`/data/library.secret`, mode 0600) and never sent
  back to the browser; the location is in `/data/library.json`.
- **Coming from the SMB/NFS overlays**: drop `docker-compose.smb.yml`/`nfs.yml` from
  `COMPOSE_FILE` and add the managed overlay. On the first start the keeper copies `NAS_HOST`,
  `SMB_SHARE`, `SMB_USERNAME`, `SMB_PASSWORD` (or `NFS_EXPORT`) from `.env`, so nothing has to be
  typed again; afterwards `SMB_PASSWORD` can go from `.env`.

It needs `cap_add: [SYS_ADMIN, DAC_READ_SEARCH]` (mounting; `mount.cifs` insists on the second)
and, on hosts with AppArmor (Ubuntu, Debian, TrueNAS SCALE, Proxmox VMs), `security_opt:
["apparmor:unconfined"]`. The app and worker still run as `PUID:PGID`; only the keeper runs as
root. If you'd rather not grant that, use one of the ways below, where Docker or the host mounts
the share (then the board cannot start while the share is unreachable, and an unmounted share
looks like an empty folder — use `LIBRARY_SENTINEL`).

### 4a. Bind mount (Docker on the NAS, or a share already mounted on the host)

```ini
LIBRARY_HOST_PATH=/mnt/tank/media/art       # TrueNAS
LIBRARY_HOST_PATH=/volume1/art              # Synology
LIBRARY_HOST_PATH=/mnt/user/art             # Unraid
```

The compose file appends `:ro`. Several shares? Mount each under `/library/<name>`
with a small `docker-compose.override.yml` (picked up automatically):

```yaml
services:
  app:
    volumes:
      - /mnt/tank/art:/library/art:ro
      - /mnt/tank/downloads/pixiv:/library/pixiv:ro
  worker:
    volumes:
      - /mnt/tank/art:/library/art:ro
      - /mnt/tank/downloads/pixiv:/library/pixiv:ro
```

(Leave `LIBRARY_HOST_PATH` pointing at an empty folder in this case.) If one of those
shares disappears, its files are **not** flagged missing; the scanner logs a warning
instead.

### 4b. NFS (Docker on another Linux machine) — recommended

On the NAS, export the art folder **read-only** to the Docker host's IP:

- **TrueNAS SCALE**: Shares → UNIX (NFS) → Add → path `/mnt/tank/media/art`,
  *Read Only* ✓, Networks/Hosts = the Docker host. No maproot needed (only reads).
- **Synology**: Control Panel → Shared Folder → *art* → Edit → NFS Permissions → Create:
  hostname = Docker host IP, privilege *Read only*, squash *No mapping*, security *sys*.
  Enable NFS v4.1 under File Services → NFS.
- **QNAP**: Control Panel → Shared Folders → Edit Shared Folder Permission → NFS host
  access → read only.

On the Docker host:

```bash
sudo apt install nfs-common
showmount -e 192.168.1.10                 # should list your export
```

`.env`:

```ini
NAS_HOST=192.168.1.10
NFS_EXPORT=/mnt/tank/media/art            # Synology: /volume1/art
NFS_VERSION=4.1                           # use 3 for older appliances
```

Start with the NFS overlay (every `docker compose` command needs both `-f` flags, or put
`COMPOSE_FILE=docker-compose.yml:docker-compose.nfs.yml` in `.env`):

```bash
docker compose -f docker-compose.yml -f docker-compose.nfs.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.nfs.yml exec worker board doctor
```

The volume uses `soft,timeo=150`: if the NAS goes away the worker gets I/O errors (and
retries later) instead of hanging forever. File ownership on NFS is the NAS's numeric
uid/gid, so `PUID`/`PGID` (or `EXTRA_GIDS`) must be able to read those files.

### 4c. SMB / CIFS (Windows shares, any NAS, Docker Desktop)

Create a NAS user with **read-only** access to the share, then on the Docker host:

```bash
sudo apt install cifs-utils     # Linux hosts only; Docker Desktop already has it
```

`.env`:

```ini
NAS_HOST=192.168.1.10
SMB_SHARE=art                   # may include a sub-folder: art/anime
SMB_USERNAME=artreader
SMB_PASSWORD=no-commas-please
SMB_VERSION=3.0                 # 2.1 for very old NAS firmware
```

```bash
docker compose -f docker-compose.yml -f docker-compose.smb.yml up -d --build
```

The overlay mounts with `uid=PUID,gid=PGID,file_mode=0444`, so the app can always read
what the SMB user can read. The password ends up in the Docker volume definition
(`docker volume inspect`); use a dedicated read-only account.

> Changed NFS/SMB settings later? Docker caches volume options. Run
> `docker compose down`, `docker volume rm artworkhostingboard_nas_library`, then up again.

### 4d. Host mount + bind mount (alternative)

If you prefer the host OS to mount the share (e.g. it is shared with other containers),
add it to `/etc/fstab` and bind-mount it as in 4a:

```fstab
192.168.1.10:/mnt/tank/media/art  /mnt/art  nfs4  ro,soft,timeo=150,_netdev,x-systemd.automount  0 0
//192.168.1.10/art  /mnt/art  cifs  ro,credentials=/root/.smb-art,uid=1000,gid=1000,vers=3.0,_netdev,x-systemd.automount  0 0
```

Then protect against "the mount failed and Docker saw an empty folder":

```bash
touch /mnt/art/.artwork-board            # on the share, once
echo "LIBRARY_SENTINEL=.artwork-board" >> .env
```

With a sentinel set, a scan refuses to run unless that file is visible. Even without it,
the scanner refuses to flag files missing when the library is empty or when more than
half of it vanished in one pass (`SCAN_MISSING_GUARD`).

### 4e. Changing the library location, folders and PC paths later

**Settings → Library** shows where the art comes from and lets you change it:

- **Change location…** edits the NAS address, share and folder, SMB/NFS version, user and
  read-only/read-write access. Docker mounts the library, not the board, so the change is
  saved as *pending* and applied on the machine that runs Docker, from the project folder:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\set-library.ps1        # Windows
  ```
  ```bash
  sh scripts/set-library.sh                                               # Linux / NAS
  ```

  The script reads the pending change, **test-mounts the new location with Docker** and
  lists it, and only then updates `.env` (keeping `.env.bak`), recreates the library volume
  and restarts the stack. If the test mount fails, nothing changes. Passwords are never
  typed into the web page: the current `SMB_PASSWORD` is used, or add `-AskPassword`
  (`--ask-password`) to enter a new one. Switching between SMB, NFS and a local folder
  needs a different compose overlay (sections 4a to 4c) and is done by hand.

  Paths are stored as `/library/...`. Pointing the same library at a new address (a new IP,
  a renamed share) keeps everything. If the new location holds *different* folders, the old
  entries are not dropped automatically (the scanner refuses to mark most of the library
  missing in one pass): once you are sure, run
  `docker compose exec app board scan --force-missing`, or keep both libraries in one share
  and use folders to index instead.
- **Folders to index** limits scanning to the folders you tick (the picker browses the
  share). Art outside them is hidden from the library and duplicate review, not deleted;
  ticking a folder again shows it again. Saving queues a scan.
- **On my PC** is how your computer reaches the same files (`X:\art`,
  `\\nas\share\art`, `/Volumes/art`). Each artwork's details then show its location with
  a Copy button. With SMB it defaults to `\\NAS_HOST\SMB_SHARE`.

### 4f. Video library

Videos have a library of their own, mounted at `/videos` next to the art library and
scanned whenever that folder has files (`.mp4 .m4v .mkv .webm .mov .avi .wmv .flv .mpg
.mpeg .ts .m2ts`). They share everything the art library has: tags, characters, search,
favourites, collections, deleting.

**A folder** (Docker on the NAS, or a disk on the Docker host):

```ini
VIDEO_HOST_PATH=/mnt/tank/anime-videos      # Docker Desktop: D:\Anime
```

**A share on the NAS**, same address and account as the art share. Add the overlay after
`docker-compose.smb.yml` and name the share (and folder):

```ini
COMPOSE_FILE=docker-compose.yml;docker-compose.smb.yml;docker-compose.smb-videos.yml;docker-compose.desktop.yml
SMB_VIDEO_SHARE=media/anime-videos
```

Then `docker compose up -d`. Settings → Library → *Video library* shows where it is
mounted and how many videos are indexed.

How videos are handled:

- **Scanning reads a few MiB, not the whole file.** A video's identity is its size plus
  three 1 MiB slices (start, middle, end), so a 2 GB episode does not cross the network on
  every scan, and renaming or moving it keeps its tags.
- **Tags and characters come from frames.** The worker samples `VIDEO_SAMPLE_FRAMES`
  keyframes (default 8; Settings → Tuning → Videos) spread across the whole video. A
  character seen in any of them tags the video; a general tag has to show up clearly in
  more than one frame; the rating is the most explicit frame's, so safe mode catches it.
  People found in the frames go to the character inbox next to picture crops, and naming a
  character there tags the videos they appear in. Cost: about as much as 8 pictures per
  video.
- **Playing.** The details view plays the video, with seeking. Below it, a strip lists
  the people found, in time order; a click jumps to that scene. H.264, VP9 and AV1 play
  in every browser, HEVC where the computer supports it. If the browser cannot play a file
  (old codecs such as MPEG-4 Part 2), the view offers the download instead.
- **Search:** `type:video` (or `type:image`), combined with anything else, e.g.
  `type:video character:frieren`.
- **On my PC:** Settings → Library → Video library maps `/videos` to your computer
  (default `\\NAS_HOST\SMB_VIDEO_SHARE`), like the art library (section 4e).
- **Deleting** works as for pictures (section 9b) with `VIDEO_MODE=rw` (and, for the SMB
  overlay, the writable `SMB_FILE_MODE`/`SMB_DIR_MODE`). A deleted video goes to
  `.artwork-board-trash/` on the video share, together with its subtitles (`ep01.ass`,
  `ep01.en.srt`) and `.nfo`.
- "Folders to index" only narrows the art library; the video library is always scanned
  whole.

### Things that live on the NAS that you do *not* want indexed

Synology `@eaDir` thumbnail folders, `#recycle`, `#snapshot`, `.zfs`, `.snapshot`,
`$RECYCLE.BIN`, macOS `._*` files and similar are skipped by default (`SCAN_EXCLUDE`).

## 5. Platform recipes

### TrueNAS SCALE (24.10 Electric Eel or newer)

1. **Datasets** (Datasets → Add Dataset), e.g. `tank/apps/artwork-board/{postgres,data,models,export}`.
   Set owner of `data`, `models`, `export` to `apps` (568:568). Leave `postgres` to the
   container (it chowns it to uid 999).
2. **Read access to the art**: Datasets → your art dataset → Edit Permissions → add an
   ACL entry for user `apps` (or a group you then put in `EXTRA_GIDS`) with *Read*. Do
   not grant write.
3. **Apps → Discover Apps → ⋮ → Install via YAML**, paste
   [`deploy/truenas/docker-compose.yaml`](../deploy/truenas/docker-compose.yaml) and
   replace every `CHANGE_ME` and path. It uses the prebuilt image from GHCR (the YAML
   installer cannot build images).
4. Open `http://truenas:30880`, set the password, and on **Where are your pictures?** choose
   *Folder on this server* and browse to the art dataset (`/host` is the NAS's `/mnt`). Then
   start the first scan from the same screen.
5. Phone: Settings → Phone app (HTTPS on port 30443).
6. GPU: Apps → Configuration → Settings → *Install NVIDIA Drivers*, switch both images to
   `:latest-cuda` and uncomment the worker `deploy:` block.

Using the shell instead of the UI also works: put the repo on a dataset and follow
section 3 with `PUID=568 PGID=568`.

### Synology DSM 7.2+ (Container Manager)

1. Create `/volume1/docker/artwork-board/{data,models,export,postgres}` in File Station.
2. Find a user that can read the art: SSH in and run `id youruser` (typically
   `uid=1026 gid=100(users)`). Use those as `PUID`/`PGID`.
3. Copy the repo to `/volume1/docker/artwork-board/app`, create `.env` there with
   `LIBRARY_HOST_PATH=/volume1/art` and the `/volume1/docker/artwork-board/...` paths.
4. Container Manager → Project → Create → set path to the `app` folder → it detects
   `docker-compose.yml` → Build. (Or `sudo docker compose up -d --build` over SSH.)
5. Low-power Celeron/Ryzen-embedded models: use `TAGGER_MODEL=wd-swinv2-tagger-v3`,
   `ONNX_THREADS=2`, and expect the first indexing run to take days for a large library.

### Unraid

Use the *Docker Compose Manager* plugin (or the CLI). `PUID=99`, `PGID=100`,
`LIBRARY_HOST_PATH=/mnt/user/art`, and keep `DATA_HOST_PATH`/`POSTGRES_HOST_PATH` on the
cache pool (`/mnt/cache/appdata/artwork-board/...`), not the array.

### Proxmox VE

Ready-made: [`deploy/proxmox/`](../deploy/proxmox/README.md) (compose file, `.env.example` and a
walk-through). The notes below are the background.

- **VM (recommended)**: Debian 12 VM, 4+ vCPU, 8 GB RAM, Docker per section 3, the board mounting
  the NAS share itself (section 4.0), or the library over **NFS** (section 4b). GPU: PCIe passthrough of the card to the VM, install the NVIDIA
  driver + Container Toolkit inside, then section 6.
- **LXC**: an *unprivileged* container cannot mount NFS/SMB itself. Mount the share on the
  Proxmox host (fstab, section 4d) and bind it in: `pct set <id> -mp0 /mnt/art,mp=/mnt/art,ro=1`.
  In an unprivileged LXC host uids are shifted by 100000, so the files must be readable by
  "other", or map a group with `lxc.idmap`. Enable *nesting* (and *keyctl*) for Docker.
  GPU in LXC: bind `/dev/nvidia*` or `/dev/dri` and match driver versions with the host.

### Docker Desktop (Windows / macOS)

Mapped drive letters and `\\nas\share` paths are not visible to containers. Use the SMB
overlay (section 4c) — the Docker VM mounts the share itself. A mapped drive tells you the
values: `net use` shows e.g. `X: \\TRUENAS\toma1`, so `SMB_SHARE=toma1/sub/folder`; use
the NAS **IP** for `NAS_HOST` (the Docker VM may not resolve Windows names).

Add `docker-compose.desktop.yml`: it keeps the database, thumbnails and models in
Docker-managed volumes, because Windows folders bind-mounted into Linux containers are
slow for hundreds of thousands of small files and unreliable for PostgreSQL. To avoid
typing every `-f`, put the list in `.env` (`;` separates files on Windows):

```ini
COMPOSE_FILE=docker-compose.yml;docker-compose.smb.yml;docker-compose.gpu.yml;docker-compose.desktop.yml
```

NVIDIA GPUs work through WSL 2 with just the Windows driver (no toolkit to install). Keep
`TAGGER_BATCH_SIZE` at 8 or lower: if GPU memory overflows, the Windows driver silently
spills into system RAM and inference becomes many times slower instead of failing.
`WORKER_CONCURRENCY=4` lets one thread scan while the others overlap NAS reads around the
GPU. Measured on an RTX 3080 over SMB: ~400 files/min scanned and ~335 images/min through
person detection + CCIP, with the NAS link (not the GPU) as the limit.

**Memory.** Docker Desktop runs the containers in a VM (`vmmemWSL` in Task Manager). Linux
keeps everything read from the NAS in its file cache, and that VM does not hand cache back
to Windows, so indexing a large library used to grow it to half of the PC's RAM (it may
use up to 50 % by default). `docker-compose.desktop.yml` therefore gives each container a
limit, which also caps the file cache charged to it: database 4 GB, web app 2 GB, worker
8 GB, so the VM stays around 10 GB. Change them in `.env` if needed:

```ini
WORKER_MEMORY_LIMIT=8g   # raise if the worker log ends in "Killed" (CPU-only inference needs more)
DB_MEMORY_LIMIT=4g       # about the database size keeps it cached; see Settings -> System
APP_MEMORY_LIMIT=2g
```

**CPU.** Indexing (and decoding videos) can use every core. In this overlay the worker has
a low CPU priority, so the web pages and the database win whenever they compete, and
`WORKER_CPUS` caps it outright, for example `WORKER_CPUS=8` on a 16-thread CPU, so the
PC itself stays responsive too (indexing then takes a little longer).

To also cap the VM itself and let it return idle cache to Windows, create
`%UserProfile%\.wslconfig` (applies to every WSL distribution; `wsl --shutdown` and a
Docker Desktop restart make it take effect):

```ini
[wsl2]
memory=24GB

[experimental]
autoMemoryReclaim=gradual
```

**Starting after Windows restarts.** If Windows comes up before the NAS, Docker's SMB mount
fails ("operation now in progress") and Docker does not retry, so the board stays down.
`scripts\start-board.ps1` waits for Docker and the NAS, then starts the stack; register it
to run at every log-on with

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1          # -Remove to undo
```

(it logs to `%TEMP%\artwork-board-start.log`).

## 6. GPU acceleration

Optional; everything works on CPU. Only the worker uses the GPU.

**NVIDIA** (driver ≥ 535 and the NVIDIA Container Toolkit on the host):

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec worker board doctor
```

`onnx_providers.available` must list `CUDAExecutionProvider`. CUDA and cuDNN come from pip
wheels inside the image, so the host needs only the driver.

**Intel iGPU / Arc** (experimental, OpenVINO): find the render group with
`stat -c %g /dev/dri/renderD128`, set `EXTRA_GIDS=<that gid>`, then
`docker compose -f docker-compose.yml -f docker-compose.intel.yml up -d --build`.

Combine overlays freely, e.g. NFS + NVIDIA:
`-f docker-compose.yml -f docker-compose.nfs.yml -f docker-compose.gpu.yml`.

## 7. Reverse proxy and login

`AUTH_MODE=password` (default) protects the API, thumbnails, crops and originals. Behind
HTTPS set `COOKIE_SECURE=true`. Example Caddyfile:

```caddyfile
art.example.lan {
    reverse_proxy 127.0.0.1:8000
}
```

Nginx: proxy to `http://127.0.0.1:8000` and set `client_max_body_size 10m;` (no uploads
are needed).

**Under a sub-path** (`https://nas.lan/artwork/`): the web UI only uses relative URLs, so a
proxy that strips the prefix needs nothing else (Caddy `handle_path /artwork/*`, Nginx
`location /artwork/ { proxy_pass http://127.0.0.1:8000/; }`). If your proxy passes the
prefix through, set `BASE_PATH=/artwork` in `.env` and `docker compose up -d`. Settings →
Library shows the address the board is reached at.

Single sign-on (Authelia, Authentik, oauth2-proxy): `AUTH_MODE=proxy-header`,
`PROXY_USER_HEADER=Remote-User` (whatever your proxy sends) and
`TRUSTED_PROXIES=<proxy IP or CIDR>` so a client on the LAN cannot forge the header.
Do not publish port 8000 to the LAN in that case (`PORT=127.0.0.1:8000`).

`AUTH_MODE=none` is only for a trusted, single-user LAN; the Settings page warns about it.

## 7b. Phone app (HTTPS)

The board installs on Android as an app (a PWA: home-screen icon, full screen, opens even when
the server is unreachable), but Android only installs web apps from an `https://` address.
`board serve` (the image's default command) therefore also listens on **8443** with a
certificate from the board's own private certificate authority (made once, kept in
`/data/tls`). **Settings → Phone app** walks through it:

1. Enter the address(es) the phone uses (`192.168.1.20`, `truenas.local`, a Tailscale name).
   The certificate is issued for them at once; no restart.
2. Scan the QR code to download the CA certificate, then on the phone: Settings → Security &
   privacy → More security settings → Encryption & credentials → Install a certificate → CA
   certificate. The page shows the fingerprint to compare.
3. Open the `https://…:8443` address (second QR code), sign in, and choose **Install app**.

Ports: `HTTPS_PORT` in `.env` is the host port (default 8443); `HTTPS_LISTEN_PORT=0` turns the
listener off. Certificates renew themselves 30 days before they expire.

Without installing a certificate: `tailscale serve --bg 8000` gives the board a trusted
`https://<machine>.<tailnet>.ts.net` address that also works away from home, or put a reverse
proxy with your own domain in front of port 8000 (below).

## 8. Keeping the NAS responsive

Indexing is CPU-heavy and reads every file a few times. On a NAS that also serves files:

| Setting (`.env` or Settings page) | Effect |
| --- | --- |
| `ONNX_THREADS=2` (≈ half the cores) | caps CPU per inference, and for the duplicate and clustering jobs |
| `WORKER_CONCURRENCY=1` | one job at a time (default) |
| `WORKER_THROTTLE_MS=200` | pause between jobs |
| `SCAN_IO_PAUSE_MS=100`, `SCAN_THREADS=2` | gentler scans on slow disks |
| `TAGGER_MODEL=wd-swinv2-tagger-v3` | ~3× faster than EVA02, slightly less accurate |
| `cpus: "4"` / `mem_limit` in `docker-compose.yml` (worker) | hard limits |
| **Processing → Pause queue** | stop claiming work (e.g. during backups) |

Rescans are cheap (size + mtime comparison, no re-reading) and run every
`SCAN_INTERVAL_MINUTES` (default 60), measured from the end of the previous scan.

## 9. Operations

**Update**

```bash
git pull
docker compose up -d --build        # or: docker compose pull && docker compose up -d
```

Migrations run automatically when `app` starts. Switching `TAGGER_MODEL` etc. later? Run
**Processing → Re-run outdated** to redo only the affected stage.

**Back up** the database (everything you named and corrected lives there):

```bash
docker compose exec -T db pg_dump -U board -Fc board > artwork-board-$(date +%F).dump
# restore into a fresh stack:
docker compose exec -T db pg_restore -U board -d board --clean < artwork-board-2026-10-18.dump
```

`/data` (thumbnails/crops) is regenerated automatically if lost; `models` re-download.

**Offline / air-gapped**: on a machine with internet,
`docker compose run --rm worker board models download default`, copy the `models` folder
to the server, set `ALLOW_MODEL_DOWNLOAD=false`.

**Logs**: `docker compose logs -f worker`. Each worker start logs one line with the
library path, readability, uid/gid and inference providers.

**Phase 0 evaluation** on your own library (detector recall, cluster purity, threshold):
`docker compose exec worker board eval --limit 500 --out /data/eval-report.html`, then
open the report from the data folder. Calibrate assignment thresholds from your own named
characters any time with **Settings → Calibrate from my data**.

## 9b. Deleting artwork and duplicates

To delete artwork you are looking at, select it in the library (Ctrl/⌘-click or
Shift-click, then **Delete…** in the selection bar) or open it and press **Delete…** (or
the `Del` key). Every copy of it leaves its folder on the NAS, together with a `.json`
metadata file next to it. You choose:

- **Move to the NAS trash** (default): the files go to `.artwork-board-trash/` on the share
  and can be restored from **Duplicates → Trash**.
- **Delete permanently**: the files are erased from the NAS right away and the artwork
  leaves the library (tags, character crops, collections). This cannot be undone, apart
  from NAS snapshots (see below).

The **Duplicates** page has three lists:

- **Same image**: one picture saved more than once (re-encoded, resized, converted). Found
  by perceptual hash, then confirmed by comparing every 16 px region of the thumbnails; every
  member of a group matches every other. The best version is preselected to keep.
- **Variants**: the same base artwork with a visible difference (expression/outfit edits,
  censored vs uncensored, text versions, pages of a set). Nothing is preselected; "show
  differences" paints the changed areas red.
- **Identical files**: the exact same file in several folders.

Reviewing works on a read-only library; *deleting* is opt-in because it is the only
feature that writes to your art ([ADR 0006](adr/0006-duplicate-deletion.md)).

Deleted files are **moved**, not deleted: into `.artwork-board-trash/` at the top of the
library share, keeping their folder structure. Restore them from **Duplicates → Trash**
(or move them back by hand). **Empty trash** deletes them for good.

To enable, in `.env`:

```ini
ALLOW_DELETE=true
LIBRARY_MODE=rw
# SMB overlay only: let the app user write
SMB_FILE_MODE=0644
SMB_DIR_MODE=0755
```

Give the NAS account write access to the share (TrueNAS: the share's ACL; for SMB the
account in `SMB_USERNAME`). Docker caches volume options, so recreate the volume once:

```bash
docker compose down
docker volume rm artworkhostingboard_nas_library
docker compose up -d
```

`board doctor` then reports the library as writable with `allow_delete: true`. Turning it
off again is `ALLOW_DELETE=false` + `LIBRARY_MODE=ro` and the same three commands.

If your NAS keeps snapshots (TrueNAS periodic snapshots, Synology Snapshot Replication),
those are a second safety net for anything removed with Empty trash.

## 10. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| Setup / Test: *mount.cifs needs the DAC_READ_SEARCH capability* (`Unable to apply new capability set`) | Add `DAC_READ_SEARCH` next to `SYS_ADMIN` under `cap_add` (section 4.0). |
| Setup / Test: *the server's security profile blocks mounting* | AppArmor: add `security_opt: ["apparmor:unconfined"]` to app and worker. |
| Setup offers only *Already mounted by Docker* | The container lacks `SYS_ADMIN`, so the keeper did not start. Use the managed overlay (section 4.0). |
| Banner *NAS offline* although the NAS is on | Settings → Library shows the keeper's last error. Wrong address after a NAS IP change is the usual cause; the keeper retries every 20 s – 2 min. |
| `exec /usr/local/bin/docker-entrypoint: no such file or directory` | Repo checked out with CRLF on Windows and an old image. Rebuild (`--build`); the Dockerfile strips CRs and `.gitattributes` keeps LF. |
| Worker log: `/library is not readable by uid …` | `PUID`/`PGID` cannot read the share. Use the files' owner from `ls -ln`, add the group to `EXTRA_GIDS`, or for SMB check the overlay's uid/gid. |
| Scan job fails: `library … is empty … probably not mounted` | Share not mounted (NFS/SMB down, wrong path). Nothing was changed. Fix the mount; `board doctor` shows what the container sees. |
| Scan log: `folder 'X' was not seen at all; not flagging …` | A top-level folder/share vanished; its files are kept as-is. If you really deleted it, run **Scan** with `force_missing` (`POST /api/scan?force_missing=true`). |
| Processing shows *Worker offline* | Worker container not running or crashed: `docker compose ps`, `docker compose logs worker`. Its healthcheck turns unhealthy after 3 min without a heartbeat. |
| `permission denied` creating `/data/...` | Host folders not owned by `PUID:PGID`: `sudo chown -R PUID:PGID data models export`. |
| NFS: `mount.nfs: access denied by server` | Export not allowed for the Docker host IP, or wrong path (Synology paths start with `/volume1/`). Try `NFS_VERSION=3`. |
| SMB: `mount error(13): Permission denied` | Wrong user/password/share, or the NAS requires a different `SMB_VERSION`. Test with `sudo mount -t cifs //NAS/share /mnt/t -o username=…,ro`. |
| Worker hangs on NFS when the NAS reboots | You are using a host `hard` mount; use the overlay or add `soft,timeo=150` to fstab. |
| GPU not used | `board doctor` → `onnx_providers.available`. Needs the `:cuda` image (gpu overlay) and the NVIDIA Container Toolkit. |
| Model download fails | No internet from the container or Hugging Face rate limit: set `HF_TOKEN`, or pre-seed `models/` (section 9). |
| Board down after Windows restarts; `docker compose ps` shows app/worker `Exited (128)` with "operation now in progress" | The NAS was not reachable when Docker started. `docker compose up -d` once it is, or install the log-on helper (Docker Desktop section, `scripts\install-autostart.ps1`). |
| `vmmemWSL` uses tens of GB of RAM | File cache in Docker Desktop's VM. Use `docker-compose.desktop.yml` (it sets per-container limits) and optionally `.wslconfig` (Docker Desktop section). |
| `set-library` says the new location cannot be mounted | Check the address, share path and user in Settings → Library, and the password (`-AskPassword`). The test mount uses the same options as `docker-compose.smb.yml`; nothing was changed. |
| Duplicates page: *Deleting is off* although `ALLOW_DELETE=true` | The library is still mounted read-only: set `LIBRARY_MODE=rw` (and the SMB modes), remove the `nas_library` volume and recreate (section 9b). |
| Thumbnails 410 *Gone* | The original file moved/vanished; the next scan finds it again by content hash. |

# Artwork Board on Proxmox

The simplest setup is a small Debian VM that runs Docker, with the board connecting to your NAS
over SMB or NFS by itself. The board starts even while the NAS is off: settings and the thumbnails
it already made keep working, and scans and tagging wait until the NAS is back.

## 1. The VM

- Debian 12, 4 or more cores, 8 GB RAM or more (16 GB is comfortable while a big library is being
  tagged), 40 GB disk. The database and thumbnails live on this disk, not on the NAS.
- Optional GPU: pass the NVIDIA card through to the VM (PCI device, "All functions", "PCI-Express"),
  install the NVIDIA driver and the NVIDIA Container Toolkit in the VM, then set
  `IMAGE_TAG=latest-cuda` and `USE_GPU=true` in `.env` and uncomment the worker's `deploy` block.

Install Docker Engine from Docker's own repository
(<https://docs.docker.com/engine/install/debian/>). Debian's `docker-compose` package is the old
v1 and won't read this file.

## 2. Start the board

```bash
mkdir -p ~/artwork-board && cd ~/artwork-board
# copy docker-compose.yml and .env.example from this folder here, then:
cp .env.example .env
nano .env                 # set POSTGRES_PASSWORD
mkdir -p data models postgres && sudo chown 568:568 data models
docker compose up -d
```

Open `http://<vm-address>:8000`, choose a password, then answer **Where are your pictures?**:

- **SMB share**: the NAS address, the share (and folder, e.g. `media/art`), and a user with read
  access. A read-only NAS user is ideal. Press **Test** to see what's inside before saving.
- **NFS share**: the NAS address and the export path, e.g. `/mnt/tank/media/art`. Allow the VM's IP
  address in the NAS's NFS share settings.

The setup screen offers the first scan once it can reach the share. You can change all of this
later in Settings → Library.

## 3. The phone app

Settings → **Phone app** walks you through it: enter the VM's address, install the board's
certificate on the phone, then open `https://<vm-address>:8443` and choose **Install app**.

## In an LXC container instead

An unprivileged LXC can't mount network shares, and that includes Docker running inside it. Two
options:

- **Mount on the Proxmox host** and bind the folder into the container
  (`pct set <id> -mp0 /mnt/art,mp=/mnt/art,ro=1`). In the board, set `HOST_BROWSE_PATH=/mnt` and
  choose **Folder on this server** → `art`. The board then can't tell when the NAS is away, so add a
  `LIBRARY_SENTINEL` file (see `docs/DOCKER_SETUP.md`).
- A **privileged** LXC with `nesting=1` and `keyctl=1`, where everything above works as in a VM. It
  is less isolated from the host.

## Updating

```bash
docker compose pull && docker compose up -d
```

The database migrates itself on start. Back it up first with
`docker compose exec db pg_dump -U board -Fc board > board.dump`.

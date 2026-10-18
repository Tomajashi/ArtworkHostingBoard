# ADR 0005: Minimise and guard reads from a network library

**Status:** accepted

The library usually lives on a NAS mounted over NFS or SMB. Two failure modes dominate:
throughput (every full read of a 500k-image library moves terabytes) and silent mount
failures (an unmounted export looks like an empty folder).

Decisions:

* **One read per file while scanning.** The scanner reads the bytes once, hashes them,
  and decodes the pHash and the 256 px grid thumbnail from memory (JPEGs at reduced scale
  via `draft`). Reads run on `SCAN_THREADS` threads to hide network latency.
* **Detection and CCIP embedding are one stage.** Crops are embedded from the image the
  detector already decoded, instead of a separate job re-reading the file. The tag stage
  writes the 1280 px preview from its decoded image too. A file is read 3 times in total
  (scan, tag, detect) instead of 5.
* **Change detection is size + mtime polling** at `SCAN_INTERVAL_MINUTES`, never inotify
  (does not work on network filesystems). The worker schedules the next scan relative to
  the end of the last one.
* **A scan never flags files missing when the library looks unmounted:** a missing or empty
  root aborts, a top-level folder that vanished entirely is skipped (one share of several
  dropped off), more than `SCAN_MISSING_GUARD` of files vanishing at once trips a guard,
  and an optional `LIBRARY_SENTINEL` file must exist. Missing files are soft-flagged only.
* **NAS metadata is excluded**: Synology `@eaDir` (full of JPEG thumbnails), recycle bins,
  snapshots, and macOS `._*` AppleDouble files (they have image extensions but are not
  images).
* **Docker mounts the share** (`docker-compose.nfs.yml` / `.smb.yml`) with `soft` NFS
  options, so a NAS outage returns I/O errors the pipeline records instead of hanging the
  worker, and an unreachable NAS blocks container start rather than indexing nothing.

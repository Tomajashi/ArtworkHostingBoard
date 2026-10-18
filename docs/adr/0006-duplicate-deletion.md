# ADR 0006: Opt-in duplicate deletion through a trash folder

**Status:** accepted

The build prompt makes the library input-only and says duplicates are "never
auto-deleted". The owner later asked to delete the extra copy of identical or near-identical
artwork from the duplicates view. Deleting is therefore allowed, with these limits:

* **Off by default.** It needs `ALLOW_DELETE=true` *and* a read-write library mount
  (`LIBRARY_MODE=rw`; for SMB also writable `SMB_FILE_MODE`/`SMB_DIR_MODE`). A read-only
  mount makes it impossible regardless of the setting.
* **Never automatic.** A human picks what to keep in the Duplicates view; a version is
  only *recommended* (most pixels, lossless format, larger file, older file).
* **Variants are not duplicates.** pHash alone grouped 61 % of a real 100k library, mostly
  pages of variant sets. Candidates are verified region by region on the thumbnails
  (calibrated with `backend/scripts/dup_calibrate.py`); only groups where every pair
  matches are "same image" with a preselected keeper. Variants get their own list with a
  difference heatmap and nothing preselected.
* **Trash, not delete.** Files move to `<library>/.artwork-board-trash/<same relative
  path>`: an instant rename on the same share, excluded from scans, restorable from the UI
  (or by moving the file back by hand; the next scan notices). Only "Empty trash", behind
  a confirmation, removes files for good.
* **Nothing is lost silently.** Keeping a version can copy the manual/imported tags,
  favourite and collections of the deleted versions onto it. Byte-identical copies
  (several paths of one image) delete a path, never the last one.
* **Paths are confined.** Every move is checked to stay inside the library, and emptying
  only removes files inside the trash folder.

## Addendum: deleting selected artwork

The owner then asked to delete any selected artwork (library selection or detail view),
with the deletion happening on the NAS. The same switches and code path apply: every copy
of the image is moved to the trash folder first, along with a `<file>.json` sidecar next
to it. "Delete permanently" is that move followed by emptying the trash for those images
only, so it inherits the path confinement; the API refuses it without `confirm=true`. Once
an image has no files left it leaves the database, and the character clusters its crops
belonged to get their size and centroid recomputed.

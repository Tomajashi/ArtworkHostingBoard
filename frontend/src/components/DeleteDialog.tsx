import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { api, post } from "../api";
import { useNotice } from "../notice";
import { href } from "../router";

export type DeleteStatus = { enabled: boolean; allow_delete: boolean; library_writable: boolean; trash_dir: string; reason: string | null };
type DeleteResult = {
  requested: number;
  trashed_files: number;
  trashed_images: number;
  deleted_files: number;
  removed_images: number;
  errors: string[];
};

const DELETE_BATCH = 5000;

/** Confirm deleting artwork from the NAS: move it to the share's trash folder, or erase it for good. */
export function DeleteDialog({ ids, onDone, onCancel }: { ids: number[]; onDone: () => void; onCancel: () => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const [permanent, setPermanent] = useState(false);
  const status = useQuery({ queryKey: ["delete-status"], queryFn: () => api<DeleteStatus>("/api/delete/status") });
  const count = ids.length;
  const what = count === 1 ? "this artwork" : `${count} artworks`;

  const remove = useMutation({
    mutationFn: async () => {
      // the API takes up to DELETE_BATCH pictures per request (a whole series selection can be more)
      const total: DeleteResult = { requested: 0, trashed_files: 0, trashed_images: 0, deleted_files: 0, removed_images: 0, errors: [] };
      for (let start = 0; start < ids.length; start += DELETE_BATCH) {
        const r = await post<DeleteResult>("/api/images/delete", { image_ids: ids.slice(start, start + DELETE_BATCH), permanent, confirm: permanent });
        total.requested += r.requested;
        total.trashed_files += r.trashed_files;
        total.trashed_images += r.trashed_images;
        total.deleted_files += r.deleted_files;
        total.removed_images += r.removed_images;
        total.errors.push(...r.errors);
      }
      return total;
    },
    onSuccess: (r) => {
      for (const key of ["search", "image", "duplicates", "trash", "stats", "clusters", "inbox", "characters", "collections", "series", "series-list"])
        void qc.invalidateQueries({ queryKey: [key] });
      const summary = permanent
        ? `Deleted ${r.removed_images} artwork(s) from the NAS permanently (${r.deleted_files} file(s)).`
        : `Moved ${r.trashed_images} artwork(s) to the NAS trash (${r.trashed_files} file(s)). Restore them from Duplicates → Trash.`;
      notice(r.errors.length ? `${summary} Problems: ${r.errors.slice(0, 3).join("; ")}` : summary);
      onDone();
    },
    onError: (e) => notice(e.message),
  });

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      // keep the detail view / grid behind the dialog from reacting
      if (["Escape", "Delete", "ArrowLeft", "ArrowRight"].includes(event.key)) event.stopPropagation();
      if (event.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onCancel]);

  const enabled = status.data?.enabled ?? false;
  // portalled to <body>: the bulk bar's transform would otherwise trap this fixed overlay
  return createPortal(
    <div
      className="modal-backdrop delete-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <section className="delete-dialog" role="dialog" aria-modal="true" aria-label="Delete artwork">
        <h2>Delete {what}?</h2>
        <p className="muted">
          Every copy of {count === 1 ? "it" : "them"} is removed from {count === 1 ? "its folder" : "their folders"} on the NAS,
          together with any <code>.json</code> metadata file next to it.
        </p>
        {status.data && !enabled && (
          <div className="warning-box">
            <b>Deleting is off.</b> {status.data.reason} See <code>docs/DOCKER_SETUP.md</code> → “Deleting artwork and duplicates”.
          </div>
        )}
        <label className={`delete-option${!permanent ? " on" : ""}`}>
          <input type="radio" name="delete-mode" checked={!permanent} onChange={() => setPermanent(false)} />
          <span>
            <b>Move to the NAS trash</b>
            <span className="muted">
              The files go to <code>{status.data?.trash_dir ?? ".artwork-board-trash"}</code> on the share and can be restored
              from <a href={href("duplicates", "trash")} onClick={onCancel}>Duplicates → Trash</a> until you empty it.
            </span>
          </span>
        </label>
        <label className={`delete-option danger${permanent ? " on" : ""}`}>
          <input type="radio" name="delete-mode" checked={permanent} onChange={() => setPermanent(true)} />
          <span>
            <b>Delete permanently</b>
            <span className="muted">The files are erased from the NAS right away and the artwork leaves the library. This cannot be undone.</span>
          </span>
        </label>
        <div className="button-row">
          <button
            className="primary danger-fill"
            disabled={!enabled || remove.isPending || !count}
            onClick={() => remove.mutate()}
            title={enabled ? "" : status.data?.reason ?? ""}
          >
            {remove.isPending ? "Deleting…" : permanent ? `Delete ${count} permanently` : `Move ${count} to trash`}
          </button>
          <button className="secondary" onClick={onCancel} autoFocus>
            Cancel
          </button>
        </div>
      </section>
    </div>,
    document.body,
  );
}

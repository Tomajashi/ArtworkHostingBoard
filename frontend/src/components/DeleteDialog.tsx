import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, post } from "../api";
import { type QueuedDelete, trackDelete, workerHint } from "../deleteJobs";
import { useNotice } from "../notice";
import { href } from "../router";
import { useModalFocusTrap } from "./Modal";

export type DeleteStatus = { enabled: boolean; allow_delete: boolean; library_writable: boolean; trash_dir: string; reason: string | null };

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
      // The server hides the pictures and answers at once; a worker job moves the files and
      // DeleteWatcher reports what it could not delete.
      let last: QueuedDelete | undefined;
      for (let start = 0; start < ids.length; start += DELETE_BATCH) {
        last = await post<QueuedDelete>("/api/images/delete", { image_ids: ids.slice(start, start + DELETE_BATCH), permanent, confirm: permanent });
        trackDelete(last);
      }
      return last;
    },
    onSuccess: (r) => {
      for (const key of ["search", "image", "duplicates", "stats", "clusters", "inbox", "characters", "collections", "series", "series-list"])
        void qc.invalidateQueries({ queryKey: [key] });
      notice(
        (permanent
          ? `Deleting ${count} artwork(s) from the NAS permanently, in the background.`
          : `Moving ${count} artwork(s) to the NAS trash in the background. Restore them from Duplicates → Trash.`) + (r ? workerHint(r) : ""),
      );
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
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef);
  // portalled to <body>: the bulk bar's transform would otherwise trap this fixed overlay
  return createPortal(
    <div
      className="modal-backdrop delete-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <section className="delete-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-label="Delete artwork">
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

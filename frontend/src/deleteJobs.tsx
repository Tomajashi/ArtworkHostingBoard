// Deletes run in the worker: the server hides the pictures and answers at once with a job id.
// This keeps track of those jobs and tells the user when one did not go through.
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useSyncExternalStore } from "react";
import { api } from "./api";
import { useNotice } from "./notice";

/** What POST /api/images/delete and /api/duplicates/resolve answer. */
export type QueuedDelete = { queued: boolean; job: number; worker_online: boolean };

type JobReport = {
  id: number;
  status: string;
  finished: boolean;
  error?: string | null;
  result?: { errors?: string[] } | null;
};

const POLL_MS = 1000;
// everything a delete can change on screen
const KEYS = ["search", "image", "duplicates", "trash", "stats", "clusters", "inbox", "characters", "collections", "series", "series-list"];

/** job id -> ids of the file copies ("Identical files" rows) it is deleting */
const jobs = new Map<number, number[]>();
const listeners = new Set<() => void>();
let count = 0;
let pendingPaths: ReadonlySet<number> = new Set();

function changed() {
  count = jobs.size;
  pendingPaths = new Set([...jobs.values()].flat());
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

/** Follow a queued delete until the worker is done with it. */
export function trackDelete(queued: QueuedDelete, pathIds: number[] = []) {
  if (typeof queued?.job !== "number") return;
  jobs.set(queued.job, pathIds);
  changed();
}

/** Added to the "in the background" notice when no worker is there to do it. */
export const workerHint = (queued: QueuedDelete) =>
  queued?.worker_online === false ? " The worker is not running: the files move once it is back." : "";

/** File copies that are being deleted right now (shown as "deleting…"). */
export const usePendingPaths = () => useSyncExternalStore(subscribe, () => pendingPaths);

/** Mounted once: polls the queued deletes, refreshes the views and reports failures. */
export function DeleteWatcher() {
  const qc = useQueryClient();
  const notice = useNotice();
  const active = useSyncExternalStore(subscribe, () => count) > 0;

  useEffect(() => {
    if (!active) return;
    let busy = false;
    const tick = async () => {
      if (busy || !jobs.size) return;
      busy = true;
      try {
        const asked = [...jobs.keys()];
        const answer = await api<{ jobs?: JobReport[] }>(`/api/delete/jobs?ids=${asked.join(",")}`);
        const byId = new Map((answer.jobs ?? []).map((job) => [job.id, job]));
        const problems: string[] = [];
        let finished = 0;
        for (const id of asked) {
          const job = byId.get(id);
          if (job && !job.finished) continue;
          jobs.delete(id);
          finished += 1;
          if (!job) continue; // the server no longer knows it
          if (job.status === "failed") problems.push(job.error || "the delete failed");
          else if (job.status === "cancelled") problems.push("the delete was cancelled");
          else problems.push(...(job.result?.errors ?? []));
        }
        if (finished) {
          changed();
          for (const key of KEYS) void qc.invalidateQueries({ queryKey: [key] });
          if (problems.length)
            notice(
              `Not everything was deleted: ${problems.slice(0, 3).join("; ")}${problems.length > 3 ? ` (and ${problems.length - 3} more)` : ""}. What is still on the NAS is back in the library.`,
            );
        }
      } catch {
        // the server did not answer: ask again on the next tick
      } finally {
        busy = false;
      }
    };
    const timer = window.setInterval(() => void tick(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [active, qc, notice]);

  return null;
}

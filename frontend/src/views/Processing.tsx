import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, del, formatEta, Job, post } from "../api";
import { useNotice } from "../notice";

type Stats = {
  images: number;
  tagged: number;
  detected: number;
  with_people: number;
  detections: number;
  embedded: number;
  clusters_new: number;
  pending_cluster_detections: number;
  missing: number;
  corrupt: number;
  duplicates: number;
  worker_paused: boolean;
  worker: { online: boolean; age_seconds?: number; current?: string[]; providers?: string[]; host?: string };
  queue: Record<string, number>;
  by_stage: Array<{ type: string; count: number }>;
  failed_by_stage: Array<{ type: string; count: number }>;
  eta: Record<string, { per_hour: number; pending: number; eta_hours: number | null }>;
  characters: { confirmed: number; suggested: number; characters: number };
};

function Progress({ label, done, total, eta }: { label: string; done: number; total: number; eta?: string }) {
  const pct = total ? Math.min(100, (done / total) * 100) : 0;
  return (
    <div className="stage">
      <div className="stage-head">
        <b>{label}</b>
        <span className="muted">
          {done.toLocaleString()} / {total.toLocaleString()} {eta}
        </span>
      </div>
      <div className="bar">
        <span style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

const ACTIONS: Array<[string, string, string]> = [
  ["/api/scan", "Scan library now", "Find new, changed and moved files"],
  ["/api/scan?rescan=true", "Full re-hash", "Re-read every file (slow on a NAS)"],
  ["/api/backfill", "Backfill missing", "Queue stages that never ran"],
  ["/api/backfill?outdated=true", "Re-run outdated", "After switching a model"],
  ["/api/cluster", "Cluster characters", "Group new crops for the inbox"],
  ["/api/characters/calibrate", "Calibrate thresholds", "From your confirmed characters"],
  ["/api/characters/prune-missing", "Prune missing characters", "Remove character tags not present on detected images"],
  ["/api/tags/rethreshold", "Re-apply thresholds", "WD14 tags from stored scores"],
  ["/api/rules/apply", "Import artists", "Folder rules + sidecars + metadata"],
  ["/api/dedup", "Group duplicates", "Near-duplicate versions"],
  ["/api/series/detect?all=true", "Find series", "Comic pages, multi-page posts"],
  ["/api/gc", "Clean cache", "Remove orphaned thumbnails, crops and old previews"],
  ["/api/export", "Export folders", "Character folders in /export"],
];

export function Processing() {
  const qc = useQueryClient();
  const notice = useNotice();
  const [filter, setFilter] = useState("");
  const stats = useQuery({ queryKey: ["stats"], queryFn: () => api<Stats>("/api/stats"), refetchInterval: 10_000 });
  const refreshStats = useMutation({
    mutationFn: () => api<Stats>("/api/stats?refresh=true"),
    onSuccess: (data) => qc.setQueryData(["stats"], data),
    onError: (e) => notice(e.message),
  });
  const jobs = useQuery({
    queryKey: ["jobs", filter],
    queryFn: () => api<{ items: Job[]; total: number }>(`/api/queue?limit=100${filter ? `&status=${filter}` : ""}`),
    refetchInterval: 5000,
  });
  const run = useMutation({
    mutationFn: (fn: () => Promise<unknown>) => fn(),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      void qc.invalidateQueries({ queryKey: ["stats"] });
    },
    onError: (e) => notice(e.message),
  });
  const s = stats.data;
  const worker = s?.worker;
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">PIPELINE</p>
          <h1>Processing</h1>
          <p>
            {worker?.online ? (
              <span className="ok">● Worker online{worker.current?.length ? ` · ${worker.current.join(", ")}` : " · idle"}</span>
            ) : (
              <span className="error">● Worker offline — start the worker container</span>
            )}
            {worker?.providers ? <span className="muted"> · {worker.providers.join(", ")}</span> : null}
          </p>
        </div>
        <div className="button-row">
          <button
            className="secondary"
            disabled={refreshStats.isPending}
            onClick={() => refreshStats.mutate()}
          >
            {refreshStats.isPending ? "Refreshing…" : "↻ Refresh stats"}
          </button>
          <button
            className="secondary"
            onClick={() => run.mutate(() => post(s?.worker_paused ? "/api/queue/resume" : "/api/queue/pause"))}
          >
            {s?.worker_paused ? "▶ Resume queue" : "⏸ Pause queue"}
          </button>
        </div>
      </div>
      {s && (
        <div className="stages">
          <Progress label="Indexed" done={s.images} total={s.images} />
          <Progress label="Tagged (WD14)" done={s.tagged} total={s.images} eta={formatEta(s.eta.tag?.eta_hours)} />
          <Progress label="People detected" done={s.detected} total={s.images} eta={formatEta(s.eta.detect?.eta_hours)} />
          <Progress label="Crops embedded (CCIP)" done={s.embedded} total={s.detections} eta={formatEta(s.eta.embed?.eta_hours)} />
          <div className="stat-tiles">
            <div><b>{s.characters.characters}</b><span>named characters</span></div>
            <div><b>{s.clusters_new}</b><span>clusters in inbox</span></div>
            <div><b>{s.characters.suggested}</b><span>need review</span></div>
            <div><b>{s.pending_cluster_detections}</b><span>crops to cluster</span></div>
            <div><b>{s.duplicates}</b><span>in duplicate groups</span></div>
            <div className={s.missing ? "warn" : ""}><b>{s.missing}</b><span>missing files</span></div>
            <div className={s.corrupt ? "warn" : ""}><b>{s.corrupt}</b><span>unreadable files</span></div>
          </div>
        </div>
      )}
      <div className="action-grid">
        {ACTIONS.map(([path, label, hint]) => (
          <button
            key={path}
            className="action"
            disabled={run.isPending}
            onClick={() =>
              run.mutate(async () => {
                if (path === "/api/characters/prune-missing") {
                  const r = await post<{ tags_removed: number; images_affected: number }>(path, { dry_run: false });
                  notice(`Removed ${r.tags_removed} non-present character tag(s) from ${r.images_affected} image(s).`);
                  return;
                }
                await post(path);
                notice(`${label}: queued.`);
              })
            }
          >
            <b>{label}</b>
            <small>{hint}</small>
          </button>
        ))}
      </div>
      <div className="toolbar">
        <h2>Jobs</h2>
        <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter jobs">
          <option value="">all</option>
          {["pending", "running", "failed", "paused", "done", "cancelled"].map((st) => (
            <option key={st} value={st}>
              {st} {s?.queue[st] ? `(${s.queue[st]})` : ""}
            </option>
          ))}
        </select>
        <span className="spacer" />
        {!!s?.queue.failed && (
          <>
            <button className="secondary" onClick={() => run.mutate(() => post("/api/queue/retry-failed"))}>
              Retry {s.queue.failed} failed
            </button>
            <button className="secondary" onClick={() => run.mutate(() => del("/api/queue/failed"))}>
              Clear failed
            </button>
          </>
        )}
        <button className="secondary" onClick={() => window.confirm("Cancel all queued jobs?") && run.mutate(() => post("/api/queue/cancel"))}>
          Cancel queued
        </button>
      </div>
      <div className="job-list">
        {jobs.data?.items.map((job) => (
          <article className="job-row" key={job.id}>
            <div className={`job-dot ${job.status}`} />
            <div className="job-info">
              <b>{job.type}</b>
              <small>
                #{job.id} · attempt {job.attempts}/{job.max_attempts}
                {job.eta_seconds ? ` · ~${Math.ceil(job.eta_seconds)}s` : ""}
                {job.finished_at ? ` · ${new Date(job.finished_at).toLocaleString()}` : ""}
              </small>
              {job.error && <small className="error">{job.error}</small>}
            </div>
            <span className={`status ${job.status}`}>{job.status}</span>
            {job.status === "running" && <progress value={job.progress_done} max={job.progress_total > 0 ? job.progress_total : undefined} />}
          </article>
        ))}
        {!jobs.data?.items.length && <p className="muted pad">No jobs.</p>}
      </div>
    </section>
  );
}

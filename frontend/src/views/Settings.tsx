import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api, del, formatBytes, post } from "../api";
import { useNotice } from "../notice";
import { quotaText, useSauceStatus } from "../components/SauceNao";
import { searchFor } from "../router";
import { useSafeMode } from "../safe";
import { LibraryPanel } from "./LibrarySettings";
import { PhonePanel } from "./PhoneApp";

type Field = { key: string; kind: "int" | "float" | "choice" | "bool"; min?: number; max?: number; choices?: string[]; default: unknown };
type SettingsPage = { values: Record<string, unknown>; overrides: Record<string, unknown>; defaults: Record<string, unknown>; schema: Field[] };

const GROUPS: Array<[string, string[]]> = [
  ["Tagging", ["general_threshold", "character_threshold", "tagger_model", "tagger_batch_size", "score_store_limit"]],
  [
    "Characters",
    [
      "assign_confirm_diff", "assign_suggest_diff", "assign_confirm_sim", "assign_suggest_sim", "knn_k", "master_weight",
      "cluster_method", "cluster_min_size", "cluster_min_samples", "inbox_min_size", "cluster_batch",
      "cluster_cosine_eps", "cluster_name_majority", "weak_label_min_sim", "auto_accept_confidence",
      "cluster_interval_minutes",
    ],
  ],
  ["Detection", ["detector_model", "detector_backend", "detector_score_threshold", "detector_max_crops", "detector_batch_size", "min_crop_pixels", "embed_model", "embed_backend", "embed_batch_size"]],
  ["Videos", ["video_sample_frames"]],
  ["NAS & performance", ["scan_interval_minutes", "scan_threads", "scan_io_pause_ms", "scan_missing_guard", "gc_interval_minutes", "preview_cache_max_mb", "gc_prune_missing_days", "worker_throttle_ms", "batch_images", "onnx_threads", "use_gpu", "gpu_profile", "gpu_mem_limit_mb"]],
  ["Display", ["safe_rating_ceiling", "safe_mode_default", "safe_mode_style", "thumb_size", "preview_size", "page_size_default", "page_size_max", "dedup_max_distance"]],
  ["Reverse search", ["saucenao_max_rating", "saucenao_min_similarity"]],
];

type Calibration = {
  ok: boolean;
  reason?: string;
  metric?: string;
  characters?: number;
  same_pairs?: number;
  different_pairs?: number;
  confirm?: number;
  suggest?: number;
  precision_at_confirm?: number;
  recall_at_suggest?: number;
  histogram?: { edges: number[]; same: number[]; different: number[] };
};

type GpuInfo = {
  use_gpu: boolean;
  gpu_profile: "balanced" | "max";
  gpu_max_active: boolean;
  gpu_backend: string;
  gpu_mem_limit_mb: number;
  configured_providers: string[];
  available_providers: string[];
  cuda_available: boolean;
  openvino_available: boolean;
  devices: Array<{ name: string; memory_total_mb: number; memory_used_mb: number; utilization_pct: number }>;
  effective_batches: { images: number; tagger: number; detector: number; embed: number };
};

type SystemInfo = {
  version: string;
  auth_mode: string;
  database: string;
  library_readable: boolean;
  warnings: string[];
  paths: Record<string, string | null>;
  gpu?: boolean;
  gpu_info?: GpuInfo;
  providers: string[];
  worker: { online: boolean; paused: boolean; concurrency: number };
  gc?: {
    ran_at?: string;
    bytes_freed?: number;
    thumbs_bytes?: number;
    crops_bytes?: number;
    cache_bytes?: number;
    thumbs_removed?: number;
    previews_evicted?: number;
    crops_removed?: number;
  } | null;
  counts: Record<string, number>;
};

type Rule = { id: number; name: string; kind: string; pattern: string; group: number; enabled: boolean; priority: number };

export function Settings() {
  return (
    <section className="content settings">
      <div className="section-heading">
        <div>
          <p className="eyebrow">SETTINGS</p>
          <h1>Settings</h1>
          <p>Changes apply immediately to the API and the worker; no restart needed (except moving the library to another share).</p>
        </div>
      </div>
      <SystemPanel />
      <GpuPanel />
      <LibraryPanel />
      <PhonePanel />
      <DisplayPanel />
      <ReverseSearchPanel />
      <CalibrationPanel />
      <Tunables />
      <RulesPanel />
      <ModelsPanel />
      <AccountPanel />
    </section>
  );
}

function SystemPanel() {
  const info = useQuery({ queryKey: ["system"], queryFn: () => api<SystemInfo>("/api/system/info") });
  const d = info.data;
  if (!d) return null;
  return (
    <div className="panel">
      <h2>System</h2>
      {d.warnings.map((w) => (
        <p key={w} className="warning-box">
          ⚠ {w}
        </p>
      ))}
      <dl className="kv">
        <dt>Version</dt><dd>{d.version}</dd>
        <dt>Library</dt><dd>{d.paths.library} {d.library_readable ? "✓ readable" : "✗ not readable"}</dd>
        <dt>Data</dt><dd>{d.paths.data}</dd>
        <dt>Export</dt><dd>{d.paths.export ?? "disabled"}</dd>
        <dt>Database</dt><dd>{d.database}</dd>
        <dt>Inference</dt><dd>{d.providers.join(", ")}</dd>
        <dt>Worker</dt><dd>{d.worker.online ? "online" : "offline"}{d.worker.paused ? " (paused)" : ""}</dd>
        <dt>Contents</dt><dd>{Object.entries(d.counts).map(([k, v]) => `${v.toLocaleString()} ${k}`).join(" · ")}</dd>
        {d.gc && (
          <>
            <dt>Cache</dt>
            <dd>
              {formatBytes((d.gc.thumbs_bytes ?? 0) + (d.gc.crops_bytes ?? 0) + (d.gc.cache_bytes ?? 0))}
              {d.gc.ran_at ? ` · cleaned ${new Date(d.gc.ran_at).toLocaleString()}` : ""}
              {d.gc.bytes_freed ? ` (−${formatBytes(d.gc.bytes_freed)})` : ""}
            </dd>
          </>
        )}
      </dl>
    </div>
  );
}

function GpuPanel() {
  const qc = useQueryClient();
  const notice = useNotice();
  const info = useQuery({ queryKey: ["system"], queryFn: () => api<SystemInfo>("/api/system/info") });
  const setMode = useMutation({
    mutationFn: (values: Record<string, unknown>) =>
      api("/api/settings", { method: "PUT", json: { values } }),
    onSuccess: (_res, values) => {
      const label = !values.use_gpu
        ? "CPU only"
        : values.gpu_profile === "max"
          ? "Max GPU"
          : "Balanced GPU";
      notice(`GPU mode set to ${label}. Applies to the next worker job.`);
      void qc.invalidateQueries({ queryKey: ["system"] });
      void qc.invalidateQueries({ queryKey: ["settings"] });
      void qc.invalidateQueries({ queryKey: ["stats"] });
    },
    onError: (e) => notice(e.message),
  });
  const g = info.data?.gpu_info;
  if (!g) return null;
  const mode: "cpu" | "balanced" | "max" = !g.use_gpu
    ? "cpu"
    : g.gpu_profile === "max"
      ? "max"
      : "balanced";
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>GPU acceleration</h2>
        <div className="button-row">
          <button
            type="button"
            className={mode === "cpu" ? "primary" : "secondary"}
            disabled={setMode.isPending}
            onClick={() => setMode.mutate({ use_gpu: false })}
          >
            CPU only
          </button>
          <button
            type="button"
            className={mode === "balanced" ? "primary" : "secondary"}
            disabled={setMode.isPending}
            onClick={() => setMode.mutate({ use_gpu: true, gpu_profile: "balanced" })}
          >
            Balanced GPU
          </button>
          <button
            type="button"
            className={mode === "max" ? "primary" : "secondary"}
            disabled={setMode.isPending}
            onClick={() => setMode.mutate({ use_gpu: true, gpu_profile: "max" })}
          >
            Max GPU
          </button>
        </div>
      </div>
      <p className="muted">
        Choose whether the worker uses your GPU: <b>Balanced GPU</b> keeps VRAM compact for desktop sharing, while{" "}
        <b>Max GPU</b> enables exhaustive cuDNN tuning, dynamic YOLOv8 batching, cross-batch CCIP embedding, and auto OOM splitting.
      </p>
      {g.use_gpu && !g.cuda_available && !g.openvino_available && (
        <p className="warning-box">
          ⚠ GPU mode is enabled, but this image only has CPUExecutionProvider (available: {g.available_providers.join(", ") || "none"}).
        </p>
      )}
      <dl className="kv">
        <dt>Device</dt>
        <dd>
          {g.devices.length
            ? g.devices
                .map(
                  (dev) =>
                    `${dev.name} (${dev.memory_used_mb.toLocaleString()} / ${dev.memory_total_mb.toLocaleString()} MB · ${dev.utilization_pct}% util)`
                )
                .join(" · ")
            : g.cuda_available
              ? "NVIDIA CUDA ready"
              : g.openvino_available
                ? "OpenVINO GPU ready"
                : "No GPU device detected"}
        </dd>
        <dt>Providers</dt>
        <dd>{g.configured_providers.join(", ")}</dd>
        <dt>Active batches</dt>
        <dd>
          claim {g.effective_batches.images} · tagger {g.effective_batches.tagger} · detector {g.effective_batches.detector} · embed{" "}
          {g.effective_batches.embed}
          {g.gpu_mem_limit_mb > 0 ? ` · VRAM cap ${g.gpu_mem_limit_mb} MB` : ""}
        </dd>
      </dl>
    </div>
  );
}

function DisplayPanel() {
  const safe = useSafeMode();
  return (
    <div className="panel">
      <h2>This browser</h2>
      <label className="check-row">
        <input type="checkbox" checked={safe.enabled} onChange={(e) => safe.set({ enabled: e.target.checked })} /> Safe mode
      </label>
      <label className="check-row">
        Above “{safe.ceiling}”:{" "}
        <select value={safe.style} onChange={(e) => safe.set({ style: e.target.value as "hide" | "blur" })}>
          <option value="hide">hide</option>
          <option value="blur">blur (click to reveal)</option>
        </select>
      </label>
    </div>
  );
}

function ReverseSearchPanel() {
  const qc = useQueryClient();
  const notice = useNotice();
  const status = useSauceStatus();
  const toggle = useMutation({
    mutationFn: (on: boolean) => api("/api/settings", { method: "PUT", json: { values: { saucenao_enabled: on } } }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
      void qc.invalidateQueries({ queryKey: ["settings"] });
    },
    onError: (e) => notice(e.message),
  });
  const cancel = useMutation({
    mutationFn: () => del<{ cancelled: number }>("/api/saucenao/queue"),
    onSuccess: (r) => {
      notice(`Cancelled ${r.cancelled} queued search(es).`);
      void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
    },
    onError: (e) => notice(e.message),
  });
  const s = status.data;
  if (!s) return null;
  return (
    <div className="panel">
      <h2>Reverse search (SauceNAO)</h2>
      <p className="muted">
        Finds where a picture was posted (pixiv, Danbooru, Twitter…) from its detail view. Each search uploads the picture's {s.upload_size} px
        thumbnail to saucenao.com, an outside service; the original never leaves the NAS. Pictures rated above “{s.max_rating}” are never sent
        (Tuning → Reverse search).
      </p>
      {!s.key_configured && (
        <p className="warning-box">
          No API key: add <code>SAUCENAO_API_KEY=…</code> to <code>.env</code> and restart the board.
        </p>
      )}
      <label className="check-row">
        <input
          type="checkbox"
          checked={s.enabled}
          disabled={toggle.isPending || (!s.enabled && !s.key_configured)}
          onChange={(e) => toggle.mutate(e.target.checked)}
        />{" "}
        Allow searching on SauceNAO
      </label>
      <dl className="kv">
        <dt>Consent</dt>
        <dd>{s.consented_at ? `given ${new Date(s.consented_at).toLocaleString()}` : "asked before the first search"}</dd>
        <dt>Searches</dt>
        <dd>{quotaText(s.quota) ?? "known after the first search"}</dd>
        <dt>Matches</dt>
        <dd>
          <a
            href="#"
            onClick={(e) => {
              e.preventDefault();
              searchFor("source:found");
            }}
          >
            show pictures with a source found
          </a>{" "}
          <span className="muted">(search source:found)</span>
        </dd>
        <dt>Queued</dt>
        <dd>
          {s.queued ? `${s.queued} picture(s) waiting to be searched ` : "nothing"}
          {s.queued > 0 && (
            <button className="link" disabled={cancel.isPending} onClick={() => cancel.mutate()}>
              cancel them
            </button>
          )}
        </dd>
        {s.cooldown && (
          <>
            <dt>Paused</dt>
            <dd>
              {s.cooldown.message} (until {new Date(s.cooldown.until).toLocaleTimeString()})
            </dd>
          </>
        )}
      </dl>
    </div>
  );
}

function Tunables() {
  const qc = useQueryClient();
  const notice = useNotice();
  const page = useQuery({ queryKey: ["settings"], queryFn: () => api<SettingsPage>("/api/settings") });
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const save = useMutation({
    mutationFn: () => api<{ applied: Record<string, unknown>; rejected: Record<string, string>; jobs: Record<string, unknown> }>("/api/settings", { method: "PUT", json: { values: draft } }),
    onSuccess: (r) => {
      setDraft({});
      const rejected = Object.entries(r.rejected);
      notice(rejected.length ? `Rejected: ${rejected.map(([k, v]) => `${k} (${v})`).join(", ")}` : `Saved ${Object.keys(r.applied).length} setting(s).${r.jobs?.rethreshold ? " Re-applying tag thresholds in the background." : ""}`);
      void qc.invalidateQueries({ queryKey: ["settings"] });
      void qc.invalidateQueries({ queryKey: ["config"] });
    },
    onError: (e) => notice(e.message),
  });
  const reset = useMutation({
    mutationFn: (key: string) => del(`/api/settings/${key}`),
    onSuccess: (_data, key) => {
      setDraft((d) => {
        if (!(key in d)) return d;
        const next = { ...d };
        delete next[key];
        return next;
      });
      void qc.invalidateQueries({ queryKey: ["settings"] });
      void qc.invalidateQueries({ queryKey: ["config"] });
    },
    onError: (e) => notice(e.message),
  });
  if (!page.data) return null;
  const fields = new Map(page.data.schema.map((f) => [f.key, f]));
  const valueOf = (key: string) => (key in draft ? draft[key] : page.data!.values[key]);
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Tuning</h2>
        <button className="primary" disabled={!Object.keys(draft).length || save.isPending} onClick={() => save.mutate()}>
          Save {Object.keys(draft).length || ""} change(s)
        </button>
      </div>
      {GROUPS.map(([title, keys]) => (
        <details key={title} open={title === "Tagging" || title === "NAS & performance"}>
          <summary>{title}</summary>
          <div className="field-grid">
            {keys
              .filter((k) => fields.has(k) || k in page.data!.values)
              .map((key) => {
                const field = fields.get(key);
                const value = valueOf(key);
                const overridden = key in page.data!.overrides;
                return (
                  <label key={key} className={`field${key in draft ? " dirty" : ""}`}>
                    <span>
                      {key.replaceAll("_", " ")}
                      {overridden && (
                        <button type="button" className="link" onClick={() => reset.mutate(key)} title={`default: ${String(page.data!.defaults[key])}`}>
                          reset
                        </button>
                      )}
                    </span>
                    {field?.kind === "bool" ? (
                      <input type="checkbox" checked={Boolean(value)} onChange={(e) => setDraft({ ...draft, [key]: e.target.checked })} />
                    ) : field?.kind === "choice" ? (
                      <select value={String(value)} onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}>
                        {field.choices?.map((c) => <option key={c}>{c}</option>)}
                      </select>
                    ) : (
                      <input
                        type={field ? "number" : "text"}
                        step={field?.kind === "float" ? "0.01" : "1"}
                        min={field?.min}
                        max={field?.max}
                        value={String(value ?? "")}
                        onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}
                      />
                    )}
                  </label>
                );
              })}
          </div>
        </details>
      ))}
    </div>
  );
}

function CalibrationPanel() {
  const qc = useQueryClient();
  const notice = useNotice();
  const result = useQuery({ queryKey: ["calibration"], queryFn: () => api<Calibration>("/api/characters/calibration"), refetchInterval: 20_000 });
  const run = useMutation({
    mutationFn: () => post("/api/characters/calibrate"),
    onSuccess: () => notice("Calibration queued; the result appears here when the worker is done."),
  });
  const apply = useMutation({
    mutationFn: () => post<{ applied: Record<string, number> }>("/api/characters/calibration/apply"),
    onSuccess: (r) => {
      notice(`Applied ${Object.entries(r.applied).map(([k, v]) => `${k}=${v}`).join(", ")}; re-assigning in the background.`);
      void qc.invalidateQueries({ queryKey: ["settings"] });
    },
    onError: (e) => notice(e.message),
  });
  const c = result.data;
  const h = c?.histogram;
  const peak = h ? Math.max(1, ...h.same, ...h.different) : 1;
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Character match thresholds</h2>
        <div className="button-row">
          <button className="secondary" onClick={() => run.mutate()}>
            Calibrate from my data
          </button>
          {c?.ok && (
            <button className="primary" onClick={() => apply.mutate()}>
              Apply
            </button>
          )}
        </div>
      </div>
      {!c?.ok ? (
        <p className="muted">{c?.reason === "not run yet" ? "Name a few characters (2+ crops each), then calibrate." : c?.reason}</p>
      ) : (
        <>
          <p>
            From {c.characters} characters ({c.same_pairs?.toLocaleString()} same / {c.different_pairs?.toLocaleString()} different pairs):
            auto-confirm at ≤ <b>{c.confirm}</b> ({((c.precision_at_confirm ?? 0) * 100).toFixed(1)}% precision), suggest at ≤{" "}
            <b>{c.suggest}</b> ({((c.recall_at_suggest ?? 0) * 100).toFixed(0)}% recall). Metric: {c.metric}.
          </p>
          {h && (
            <div className="histogram" aria-label="distance histogram">
              {h.same.map((v, i) => (
                <div key={i} className="hbar" title={`${h.edges[i]}–${h.edges[i + 1]}: same ${v}, different ${h.different[i]}`}>
                  <span className="same" style={{ height: `${(v / peak) * 100}%` }} />
                  <span className="diff" style={{ height: `${(h.different[i] / peak) * 100}%` }} />
                </div>
              ))}
            </div>
          )}
          <p className="muted legend">
            <i className="same" /> same character <i className="diff" /> different characters — lower distance = more alike
          </p>
        </>
      )}
    </div>
  );
}

function RulesPanel() {
  const qc = useQueryClient();
  const notice = useNotice();
  const rules = useQuery({ queryKey: ["rules"], queryFn: () => api<Rule[]>("/api/rules") });
  const [form, setForm] = useState({ name: "", kind: "folder_regex", pattern: "", group: 1 });
  const [bulk, setBulk] = useState({ folder: "", artist: "" });
  const refresh = () => void qc.invalidateQueries({ queryKey: ["rules"] });
  const create = useMutation({
    mutationFn: () => post("/api/rules", { ...form, enabled: true, priority: 50 }),
    onSuccess: () => {
      setForm({ name: "", kind: "folder_regex", pattern: "", group: 1 });
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  const remove = useMutation({ mutationFn: (id: number) => del(`/api/rules/${id}`), onSuccess: refresh });
  const assign = useMutation({
    mutationFn: () => post<{ images: number }>(`/api/rules/bulk-assign?folder=${encodeURIComponent(bulk.folder)}&artist=${encodeURIComponent(bulk.artist)}`),
    onSuccess: (r) => notice(`Tagged ${r.images} image(s).`),
    onError: (e) => notice(e.message),
  });
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Artist & series import</h2>
        <button
          className="secondary"
          onClick={() =>
            void post("/api/rules/apply")
              .then(() => notice("Import queued."))
              .catch((e: Error) => notice(e.message))
          }
        >
          Run import
        </button>
      </div>
      <p className="muted">
        gallery-dl / PixivUtil2 / booru sidecar <code>.json</code> files, PNG text and EXIF are read automatically. Add regex rules for
        folder layouts, e.g. <code>^artists/([^/]+)/</code> (group 1 = artist), matched against the library-relative path.
      </p>
      <table className="rules">
        <tbody>
          {rules.data?.map((r) => (
            <tr key={r.id}>
              <td>{r.name}</td>
              <td>{r.kind}</td>
              <td><code>{r.pattern}</code></td>
              <td>group {r.group}</td>
              <td><button className="link danger" onClick={() => remove.mutate(r.id)}>delete</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <input placeholder="rule name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
        <select value={form.kind} onChange={(e) => setForm({ ...form, kind: e.target.value })}>
          <option value="folder_regex">artist from folder</option>
          <option value="filename_regex">artist from filename</option>
          <option value="series_regex">series from path</option>
          <option value="character_regex">character from path</option>
        </select>
        <input placeholder="regex" value={form.pattern} onChange={(e) => setForm({ ...form, pattern: e.target.value })} required />
        <input type="number" className="num" min={0} value={form.group} onChange={(e) => setForm({ ...form, group: Number(e.target.value) })} />
        <button className="primary">Add rule</button>
      </form>
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); assign.mutate(); }}>
        <input placeholder="folder (relative), e.g. downloads/wamu" value={bulk.folder} onChange={(e) => setBulk({ ...bulk, folder: e.target.value })} required />
        <input placeholder="artist" value={bulk.artist} onChange={(e) => setBulk({ ...bulk, artist: e.target.value })} required />
        <button className="secondary">Tag whole folder</button>
      </form>
    </div>
  );
}

function ModelsPanel() {
  const models = useQuery({
    queryKey: ["models"],
    queryFn: () => api<{ models: Array<{ key: string; kind: string; license: string; present: boolean; size_bytes: number; notes: string }>; selected: Record<string, string>; allow_download: boolean; disk_bytes: number }>("/api/models"),
  });
  const m = models.data;
  if (!m) return null;
  const selected = new Set(Object.values(m.selected));
  return (
    <div className="panel">
      <h2>Models</h2>
      <p className="muted">
        {formatBytes(m.disk_bytes)} on disk · downloads {m.allow_download ? "allowed (first use fetches from Hugging Face)" : "disabled (offline)"}
      </p>
      <table className="rules">
        <tbody>
          {m.models.filter((x) => x.kind !== "fallback").map((x) => (
            <tr key={x.key} className={selected.has(x.key) ? "selected-row" : ""}>
              <td>{selected.has(x.key) ? "● " : ""}{x.key}</td>
              <td>{x.kind}</td>
              <td>{x.present ? `✓ ${formatBytes(x.size_bytes)}` : "not downloaded"}</td>
              <td className="muted">{x.license}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AccountPanel() {
  const notice = useNotice();
  const config = useQuery({ queryKey: ["config"], queryFn: () => api<{ auth_mode: string }>("/api/config") });
  const [pw, setPw] = useState({ current: "", new: "" });
  const change = useMutation({
    mutationFn: () => post("/api/password", pw),
    onSuccess: () => {
      setPw({ current: "", new: "" });
      notice("Password changed.");
    },
    onError: (e) => notice(e.message),
  });
  if (config.data?.auth_mode !== "password") return null;
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Account</h2>
        <button
          className="secondary"
          onClick={() =>
            void post("/api/logout")
              .then(() => window.location.reload())
              .catch((e: Error) => notice(e.message))
          }
        >
          Log out
        </button>
      </div>
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); change.mutate(); }}>
        <input type="password" placeholder="current password" value={pw.current} onChange={(e) => setPw({ ...pw, current: e.target.value })} required />
        <input type="password" placeholder="new password (8+)" value={pw.new} onChange={(e) => setPw({ ...pw, new: e.target.value })} required minLength={8} />
        <button className="secondary">Change password</button>
      </form>
    </div>
  );
}

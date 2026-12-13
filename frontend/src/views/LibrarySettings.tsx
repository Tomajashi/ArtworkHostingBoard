import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, copyText, del, SetupPage } from "../api";
import { useNotice } from "../notice";
import { LocationForm, StateLine } from "./Setup";

type Location = {
  source: "bind" | "smb" | "nfs";
  url: string;
  mounted_at: string;
  library_mode: string;
  readable: boolean;
  writable: boolean;
  nas_host: string;
  smb_share: string;
  smb_version: string;
  smb_username: string;
  nfs_export: string;
  nfs_version: string;
  library_host_path: string;
};
type LocationPage = {
  setup?: SetupPage;
  current: Location;
  pending: Partial<Location> | null;
  changes: Record<string, [string, string]>;
  apply: { windows: string; linux: string };
  smb_versions: string[];
  nfs_versions: string[];
  scan_folders: string[];
  client_root: string;
  client_root_is_default: boolean;
  base_path: string;
  videos?: {
    enabled: boolean;
    mounted_at: string;
    source: string;
    readable: boolean;
    count: number;
    sample_frames: number;
    client_root: string;
    client_root_is_default: boolean;
  };
};
type Folders = { under: string; parent: string | null; folders: Array<{ name: string; path: string; included: boolean }>; truncated: boolean };

const SOURCE_NAME = { bind: "Folder on this host", smb: "SMB share", nfs: "NFS export" };
const FIELD_NAME: Record<string, string> = {
  nas_host: "NAS address",
  smb_share: "share and folder",
  smb_version: "SMB version",
  smb_username: "user",
  nfs_export: "export path",
  nfs_version: "NFS version",
  library_host_path: "folder",
  library_mode: "access",
};

/** Settings -> Library: where the art comes from, which folders count, PC paths, web address. */
export function LibraryPanel() {
  const page = useQuery({ queryKey: ["library-location"], queryFn: () => api<LocationPage>("/api/library/location") });
  const p = page.data;
  if (!p) return null;
  return (
    <div className="panel library-panel" data-testid="library-panel">
      <h2>Library</h2>
      {p.setup?.managed ? <ManagedLocation setup={p.setup} /> : <LocationSection page={p} />}
      {p.videos && <VideoSection videos={p.videos} />}
      <FoldersSection chosen={p.scan_folders} />
      <ClientPathSection page={p} />
      <WebAddressSection basePath={p.base_path} />
    </div>
  );
}

/** The board mounts the library itself: show how that goes, change it right here. */
function ManagedLocation({ setup }: { setup: SetupPage }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const [editing, setEditing] = useState(false);
  const cfg = setup.config;
  return (
    <section className="library-section" data-testid="managed-location">
      <div className="panel-head">
        <h3>Where the art comes from</h3>
        {!editing && (
          <button className="secondary" onClick={() => setEditing(true)}>
            {cfg ? "Change location…" : "Set up…"}
          </button>
        )}
      </div>
      <StateLine state={setup.state} />
      {setup.worker && setup.worker !== setup.state.state && (
        <p className="muted">The worker sees the library as {setup.worker}; it reconnects on its own.</p>
      )}
      <dl className="kv">
        <dt>Location</dt>
        <dd>{cfg?.url ? <code>{cfg.url}</code> : "not set up yet"}</dd>
        {cfg && cfg.kind !== "docker" && (
          <>
            <dt>Mounted at</dt>
            <dd>
              {setup.mounted_at} · {cfg.mode === "rw" ? "read-write" : "read-only"}
              {cfg.kind === "smb" && ` · user ${cfg.username || "guest"}`}
            </dd>
          </>
        )}
      </dl>
      {editing && (
        <LocationForm
          setup={setup}
          onCancel={() => setEditing(false)}
          onSaved={(page) => {
            setEditing(false);
            for (const key of ["library-location", "library-status", "config"]) void qc.invalidateQueries({ queryKey: [key] });
            notice(page.state.state === "online" ? "Connected. Run a scan from Processing to pick up the pictures." : "Saved. The board keeps trying to connect.");
          }}
        />
      )}
    </section>
  );
}

function LocationSection({ page }: { page: LocationPage }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const cur = page.current;
  const [editing, setEditing] = useState(false);
  const [form, setForm] = useState<Partial<Location>>({});
  const startEdit = () => {
    setForm({ ...cur });
    setEditing(true);
  };
  const save = useMutation({
    mutationFn: () => api<LocationPage>("/api/library/location", { method: "PUT", json: { ...form, source: cur.source } }),
    onSuccess: (r) => {
      qc.setQueryData(["library-location"], r);
      setEditing(false);
      notice("Saved as a pending change. Apply it on the PC that runs Docker (see below).");
    },
    onError: (e) => notice(e.message),
  });
  const cancel = useMutation({
    mutationFn: () => del<LocationPage>("/api/library/location/pending"),
    onSuccess: (r) => qc.setQueryData(["library-location"], r),
  });
  const field = (key: keyof Location, label: string, placeholder = "") => (
    <label className="field">
      <span>{label}</span>
      <input value={String(form[key] ?? "")} placeholder={placeholder} onChange={(e) => setForm({ ...form, [key]: e.target.value })} />
    </label>
  );
  const choice = (key: keyof Location, label: string, options: string[]) => (
    <label className="field">
      <span>{label}</span>
      <select value={String(form[key] ?? "")} onChange={(e) => setForm({ ...form, [key]: e.target.value })}>
        {options.map((o) => (
          <option key={o}>{o}</option>
        ))}
      </select>
    </label>
  );

  return (
    <section className="library-section">
      <div className="panel-head">
        <h3>Where the art comes from</h3>
        {!editing && (
          <button className="secondary" onClick={startEdit}>
            Change location…
          </button>
        )}
      </div>
      <dl className="kv">
        <dt>{SOURCE_NAME[cur.source]}</dt>
        <dd>
          <code>{cur.url}</code>
        </dd>
        <dt>Mounted at</dt>
        <dd>
          {cur.mounted_at} · {cur.library_mode === "rw" ? "read-write" : "read-only"} · {cur.readable ? "✓ readable" : "✗ not readable"}
          {cur.library_mode === "rw" && (cur.writable ? " · ✓ writable" : " · ✗ not writable")}
        </dd>
      </dl>
      {editing && (
        <form
          className="location-form"
          onSubmit={(e) => {
            e.preventDefault();
            save.mutate();
          }}
        >
          <div className="field-grid">
            {cur.source !== "bind" && field("nas_host", "NAS address", "192.168.0.10 or nas.local")}
            {cur.source === "smb" && field("smb_share", "Share and folder", "art/anime")}
            {cur.source === "smb" && choice("smb_version", "SMB version", page.smb_versions)}
            {cur.source === "smb" && field("smb_username", "User")}
            {cur.source === "nfs" && field("nfs_export", "Export path", "/mnt/tank/art")}
            {cur.source === "nfs" && choice("nfs_version", "NFS version", page.nfs_versions)}
            {cur.source === "bind" && field("library_host_path", "Folder on the Docker host", "/mnt/art")}
            <label className="field">
              <span>Access</span>
              <select value={form.library_mode ?? "ro"} onChange={(e) => setForm({ ...form, library_mode: e.target.value })}>
                <option value="ro">read-only</option>
                <option value="rw">read-write (needed for deleting)</option>
              </select>
            </label>
          </div>
          <p className="muted">
            The password is not entered here: it stays in <code>.env</code> on the Docker host, and the apply script can ask for a new one.
          </p>
          <div className="button-row">
            <button className="primary" disabled={save.isPending}>
              Save change
            </button>
            <button type="button" className="secondary" onClick={() => setEditing(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}
      {page.pending && (
        <div className="pending-box" data-testid="pending-location">
          <b>Pending change, not applied yet.</b> Docker mounts the library, so the board cannot switch shares by itself.
          <table className="rules">
            <tbody>
              {Object.entries(page.changes).map(([key, [from, to]]) => (
                <tr key={key}>
                  <td>{FIELD_NAME[key] ?? key}</td>
                  <td>
                    <code>{from || "—"}</code>
                  </td>
                  <td>→</td>
                  <td>
                    <code>{to}</code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            Apply it on the PC that runs Docker, from the board&apos;s folder. The script test-mounts the new location first and changes
            nothing if that fails; add <code>-AskPassword</code> / <code>--ask-password</code> for a different password.
          </p>
          <Command label="Windows" text={page.apply.windows} />
          <Command label="Linux / NAS" text={page.apply.linux} />
          <button className="link danger" onClick={() => cancel.mutate()}>
            Discard pending change
          </button>
        </div>
      )}
    </section>
  );
}

function VideoSection({ videos }: { videos: NonNullable<LocationPage["videos"]> }) {
  return (
    <section className="library-section" data-testid="video-library">
      <h3>Video library</h3>
      {videos.enabled ? (
        <dl className="kv">
          <dt>Videos</dt>
          <dd>
            <code>{videos.source || videos.mounted_at}</code> → {videos.mounted_at} · {videos.readable ? "✓ readable" : "✗ not readable"}
          </dd>
          <dt>Indexed</dt>
          <dd>
            {videos.count.toLocaleString()} video(s) · tagged and searched for characters from {videos.sample_frames} frames each (Tuning →
            Videos)
          </dd>
        </dl>
      ) : (
        <p className="muted">
          No video library is mounted. Point <code>VIDEO_HOST_PATH</code> at a folder, or add <code>docker-compose.smb-videos.yml</code>{" "}
          with <code>SMB_VIDEO_SHARE</code> for a share on the NAS (docs/DOCKER_SETUP.md, “Video library”).
        </p>
      )}
      <p className="muted">
        Find videos with <code>type:video</code>; characters found in them appear in the inbox next to picture crops.
      </p>
      {videos.enabled && (
        <ClientPathForm
          settingKey="video_client_path"
          root={videos.client_root}
          isDefault={videos.client_root_is_default}
          label="Video library path on my PC"
          sample="episode.mkv"
        />
      )}
    </section>
  );
}

function Command({ label, text }: { label: string; text: string }) {
  const notice = useNotice();
  return (
    <div className="command">
      <span className="muted">{label}</span>
      <code>{text}</code>
      <button className="link" onClick={() => void copyText(text).then((ok) => notice(ok ? "Command copied." : "Could not copy; select it instead."))}>
        Copy
      </button>
    </div>
  );
}

function FoldersSection({ chosen }: { chosen: string[] }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const [under, setUnder] = useState("");
  const chosenKey = chosen.join("\n");
  const [draft, setDraft] = useState<string[]>(chosen);
  useEffect(() => setDraft(chosenKey ? chosenKey.split("\n") : []), [chosenKey]);
  const folders = useQuery({
    queryKey: ["library-folders", under],
    queryFn: () => api<Folders>(`/api/library/folders?under=${encodeURIComponent(under)}`),
  });
  const save = useMutation({
    mutationFn: () => api("/api/settings", { method: "PUT", json: { values: { scan_folders: draft.join("\n") } } }),
    onSuccess: () => {
      notice(draft.length ? `Indexing ${draft.length} folder(s); a scan is queued.` : "Indexing the whole library; a scan is queued.");
      for (const key of ["library-location", "settings", "search", "duplicates", "stats"]) void qc.invalidateQueries({ queryKey: [key] });
    },
    onError: (e) => notice(e.message),
  });
  const dirty = draft.join("\n") !== chosen.join("\n");
  const toggle = (path: string) => setDraft(draft.includes(path) ? draft.filter((f) => f !== path) : [...draft, path]);
  const crumbs = under ? under.split("/") : [];

  return (
    <section className="library-section">
      <div className="panel-head">
        <h3>Folders to index</h3>
        <button className="primary" disabled={!dirty || save.isPending} onClick={() => save.mutate()}>
          Save folders
        </button>
      </div>
      <p className="muted">
        Only these folders are scanned; art outside them is hidden from the library and duplicate review (nothing is deleted, and
        adding a folder back shows it again).
      </p>
      <div className="chip-list" data-testid="chosen-folders">
        {draft.length ? (
          draft.map((f) => (
            <span className="chip" key={f}>
              {f}
              <button className="link" aria-label={`Remove ${f}`} onClick={() => toggle(f)}>
                ✕
              </button>
            </span>
          ))
        ) : (
          <span className="muted">Whole library</span>
        )}
        {draft.length > 0 && (
          <button className="link" onClick={() => setDraft([])}>
            Index the whole library
          </button>
        )}
      </div>
      <div className="folder-picker">
        <div className="crumbs">
          <button className="link" onClick={() => setUnder("")}>
            Library
          </button>
          {crumbs.map((name, i) => (
            <span key={i}>
              {" / "}
              <button className="link" onClick={() => setUnder(crumbs.slice(0, i + 1).join("/"))}>
                {name}
              </button>
            </span>
          ))}
        </div>
        {folders.isError && <p className="error">{folders.error.message}</p>}
        {folders.data && !folders.data.folders.length && <p className="muted">No sub-folders here.</p>}
        <ul className="folder-list">
          {folders.data?.folders.map((f) => (
            <li key={f.path}>
              <label>
                <input type="checkbox" checked={draft.includes(f.path)} onChange={() => toggle(f.path)} /> {f.name}
              </label>
              <button className="link" onClick={() => setUnder(f.path)} aria-label={`Open ${f.name}`}>
                open ›
              </button>
            </li>
          ))}
        </ul>
        {folders.data?.truncated && <p className="muted">Showing the first 1000 folders.</p>}
      </div>
    </section>
  );
}

function ClientPathSection({ page }: { page: LocationPage }) {
  return (
    <section className="library-section">
      <h3>On my PC</h3>
      <p className="muted">
        How your computer reaches the library: a drive letter (<code>X:\art</code>), a network path (<code>\\nas\share\art</code>) or a
        mount (<code>/Volumes/art</code>). Each artwork then shows its file location with a Copy button.
      </p>
      <ClientPathForm
        settingKey="library_client_path"
        root={page.client_root}
        isDefault={page.client_root_is_default}
        label="Library path on my PC"
        sample="art.png"
      />
    </section>
  );
}

/** One "where is this on my PC" root (art library or video library). */
function ClientPathForm({
  settingKey,
  root,
  isDefault,
  label,
  sample,
}: {
  settingKey: string;
  root: string;
  isDefault: boolean;
  label: string;
  sample: string;
}) {
  root = root ?? "";
  const qc = useQueryClient();
  const notice = useNotice();
  const [value, setValue] = useState(isDefault ? "" : root);
  const refresh = () => {
    void qc.invalidateQueries({ queryKey: ["library-location"] });
    void qc.invalidateQueries({ queryKey: ["image"] });
  };
  const save = useMutation({
    mutationFn: () => api("/api/settings", { method: "PUT", json: { values: { [settingKey]: value } } }),
    onSuccess: () => {
      notice("Saved. Details now show where each file is on your PC.");
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  const reset = useMutation({ mutationFn: () => del(`/api/settings/${settingKey}`), onSuccess: refresh });
  const windows = /\\|^[A-Za-z]:/.test(value || root);
  const example = (value || root).replace(/[\\/]+$/, "") + (windows ? `\\folder\\${sample}` : `/folder/${sample}`);
  return (
    <>
      <form
        className="inline-form"
        onSubmit={(e) => {
          e.preventDefault();
          save.mutate();
        }}
      >
        <input
          aria-label={label}
          className="wide"
          value={value}
          placeholder={isDefault && root ? `${root} (from the share)` : "X:\\art"}
          onChange={(e) => setValue(e.target.value)}
        />
        <button className="primary" disabled={save.isPending}>
          Save
        </button>
        {!isDefault && (
          <button
            type="button"
            className="secondary"
            onClick={() => {
              setValue("");
              reset.mutate();
            }}
          >
            Use default
          </button>
        )}
      </form>
      {(value || root) && (
        <p className="muted">
          Example: <code>{example}</code>
        </p>
      )}
    </>
  );
}

function WebAddressSection({ basePath }: { basePath: string }) {
  const here = window.location.origin + window.location.pathname;
  return (
    <section className="library-section">
      <h3>Web address</h3>
      <dl className="kv">
        <dt>This board</dt>
        <dd>
          <code>{here}</code>
        </dd>
        <dt>Base path</dt>
        <dd>{basePath ? <code>{basePath}</code> : "none"}</dd>
      </dl>
      <p className="muted">
        The board works at any address, including a sub-path behind a reverse proxy (<code>https://nas/artwork/</code>). If the proxy
        passes the sub-path through instead of removing it, set <code>BASE_PATH=/artwork</code> in <code>.env</code> and restart. To use
        another port, change <code>PORT</code>.
      </p>
    </section>
  );
}

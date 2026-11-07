import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api, HostFolders, LibraryConfig, LibraryKind, LibraryState, LocationTest, post, put, SetupPage } from "../api";
import { navigate } from "../router";

const KINDS: Array<{ kind: LibraryKind; title: string; text: string }> = [
  { kind: "smb", title: "SMB share", text: "A NAS or Windows share, like \\\\nas\\art (TrueNAS, Synology, Windows)." },
  { kind: "nfs", title: "NFS share", text: "An NFS export from a NAS, like nas:/mnt/tank/art." },
  { kind: "folder", title: "Folder on this server", text: "Pictures on a disk of the machine the board runs on." },
  { kind: "docker", title: "Already mounted by Docker", text: "Use the folder the compose file puts at /library." },
];

const DEFAULT_VERSION: Partial<Record<LibraryKind, string>> = { smb: "3.0", nfs: "4.1" };

/** "● Online", "● Offline: can't reach nas (retrying in 40 s)", … */
export function StateLine({ state, label = "Library" }: { state: LibraryState; label?: string }) {
  const words = { online: "online", offline: "offline", connecting: "connecting…", unconfigured: "not set up" }[state.state];
  return (
    <p className={`state-line ${state.state}`} data-testid="library-state">
      <span className="dot" aria-hidden="true" />
      <b>
        {label} {words}
      </b>
      {state.state === "online" && state.empty && <span> · the folder is empty</span>}
      {state.state === "offline" && state.error && <span> · {state.error}</span>}
      {state.state === "offline" && state.retry_in ? <span className="muted"> (next try in {state.retry_in} s)</span> : null}
    </p>
  );
}

function TestResult({ result }: { result: LocationTest }) {
  if (!result.ok)
    return (
      <p className="test-result bad" role="alert">
        ✗ {result.error ?? "That didn't work."}
      </p>
    );
  const count = result.count ?? 0;
  return (
    <div className="test-result ok" data-testid="test-result">
      <b>✓ Connected</b> ·{" "}
      {count ? `${count >= 1000 ? "1000+" : count} ${count === 1 ? "item" : "items"} in the top folder` : "the folder is empty"}
      {result.sample?.length ? <span className="sample">{result.sample.join(" · ")}</span> : null}
    </div>
  );
}

/** Folders under /host (the server's own disks, bound read-only into the container). */
function HostFolderPicker({ value, available, onPick }: { value?: string; available: boolean; onPick: (folder: string) => void }) {
  const [under, setUnder] = useState(value ?? "");
  const list = useQuery({
    queryKey: ["host-folders", under],
    queryFn: () => api<HostFolders>(`/api/library/host-folders?under=${encodeURIComponent(under)}`),
    enabled: available,
    retry: false,
  });
  if (!available)
    return (
      <p className="muted">
        No server folders are shared with the board yet. Add a volume like <code>/mnt:/host:ro</code> to the app and worker in the compose
        file, restart, and pick the folder here.
      </p>
    );
  const parent = list.data?.parent && list.data.parent !== "." ? list.data.parent : "";
  const chosen = value === under;
  return (
    <div className="host-picker" data-testid="host-picker">
      <div className="host-path">
        <code>{list.data?.path ?? "/host"}</code>
        {under && (
          <button type="button" className="link" onClick={() => setUnder(parent)}>
            ‹ Up
          </button>
        )}
        <span className="spacer" />
        <button type="button" className={chosen ? "secondary on" : "secondary"} aria-pressed={chosen} onClick={() => onPick(under)}>
          {chosen ? "✓ Using this folder" : "Use this folder"}
        </button>
      </div>
      {list.isError && <p className="error">{list.error.message}</p>}
      {list.data && (
        <ul className="host-folders">
          {list.data.folders.map((name) => (
            <li key={name}>
              <button type="button" className="link" onClick={() => setUnder(under ? `${under}/${name}` : name)}>
                📁 {name}
              </button>
            </li>
          ))}
          {!list.data.folders.length && <li className="muted">No folders inside.</li>}
        </ul>
      )}
    </div>
  );
}

/** Choose where the pictures are: test it, then save (the board mounts it and keeps it mounted). */
export function LocationForm({ setup, onSaved, onCancel }: { setup: SetupPage; onSaved: (page: SetupPage) => void; onCancel?: () => void }) {
  const [form, setForm] = useState<LibraryConfig>(() => setup.config ?? { kind: setup.managed ? "smb" : "docker", mode: "ro" });
  const [password, setPassword] = useState("");
  const [result, setResult] = useState<LocationTest | null>(null);
  const kept = setup.config?.kind === "smb" && Boolean(setup.config.has_password) && form.kind === "smb";
  // an empty password field keeps the stored one; without one stored it means "no password"
  const body = () => ({ config: form, password: form.kind !== "smb" ? null : password || (kept ? null : "") });
  const test = useMutation({
    mutationFn: () => post<LocationTest>("/api/library/test", body()),
    onSuccess: setResult,
    onError: (e) => setResult({ ok: false, error: e.message }),
  });
  const save = useMutation({
    mutationFn: () => put<SetupPage>("/api/library/setup", body()),
    onSuccess: onSaved,
    onError: (e) => setResult({ ok: false, error: e.message }),
  });
  const set = (change: Partial<LibraryConfig>) => {
    setForm({ ...form, ...change });
    setResult(null);
  };
  const field = (key: "host" | "share" | "username" | "export", label: string, placeholder: string) => (
    <label className="field">
      <span>{label}</span>
      <input value={form[key] ?? ""} placeholder={placeholder} onChange={(e) => set({ [key]: e.target.value })} autoComplete="off" />
    </label>
  );
  const versions = form.kind === "smb" ? setup.smb_versions : setup.nfs_versions;

  return (
    <form
      className="location-form setup-form"
      onSubmit={(e) => {
        e.preventDefault();
        save.mutate();
      }}
    >
      <div className="kind-cards" role="radiogroup" aria-label="Where the pictures are">
        {KINDS.map((k) => (
          <button
            type="button"
            role="radio"
            key={k.kind}
            aria-checked={form.kind === k.kind}
            className={`kind-card${form.kind === k.kind ? " on" : ""}`}
            disabled={!setup.managed && k.kind !== "docker"}
            onClick={() => set({ kind: k.kind, version: undefined })}
          >
            <b>{k.title}</b>
            <span>{k.text}</span>
          </button>
        ))}
      </div>
      {!setup.managed && (
        <p className="muted">
          This container can&apos;t connect to shares itself: it needs the <code>SYS_ADMIN</code> capability (see docs/DOCKER_SETUP.md). Until
          then Docker decides what is at <code>{setup.mounted_at}</code>.
        </p>
      )}
      {form.kind !== "docker" && form.kind !== "folder" && (
        <div className="field-grid">
          {field("host", "NAS address", "192.168.1.10 or nas.local")}
          {form.kind === "smb" && field("share", "Share (and folder)", "art  or  art/anime")}
          {form.kind === "nfs" && field("export", "Export path", "/mnt/tank/art")}
          {form.kind === "smb" && field("username", "User name", "empty for guest access")}
          {form.kind === "smb" && (
            <label className="field">
              <span>Password</span>
              <input
                type="password"
                value={password}
                placeholder={kept ? "unchanged" : ""}
                autoComplete="new-password"
                onChange={(e) => {
                  setPassword(e.target.value);
                  setResult(null);
                }}
              />
            </label>
          )}
          <label className="field">
            <span>{form.kind === "smb" ? "SMB version" : "NFS version"}</span>
            <select value={form.version ?? DEFAULT_VERSION[form.kind]} onChange={(e) => set({ version: e.target.value })}>
              {versions.map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </label>
        </div>
      )}
      {form.kind === "folder" && <HostFolderPicker value={form.folder} available={setup.host_folders} onPick={(folder) => set({ folder })} />}
      {form.kind === "docker" && (
        <p className="muted">
          The board reads whatever is mounted at <code>{setup.mounted_at}</code>.
        </p>
      )}
      {form.kind !== "docker" && (
        <label className="field narrow">
          <span>Access</span>
          <select value={form.mode} onChange={(e) => set({ mode: e.target.value as "ro" | "rw" })}>
            <option value="ro">read-only (recommended)</option>
            <option value="rw">read-write (needed for deleting from the NAS)</option>
          </select>
        </label>
      )}
      {result && <TestResult result={result} />}
      <div className="button-row">
        <button type="button" className="secondary" disabled={test.isPending} onClick={() => test.mutate()}>
          {test.isPending ? "Testing…" : "Test"}
        </button>
        <button className="primary" disabled={save.isPending || (form.kind === "folder" && form.folder === undefined)}>
          {save.isPending ? "Connecting…" : "Save and connect"}
        </button>
        {form.kind === "folder" && form.folder === undefined && <span className="muted">Pick a folder first.</span>}
        {onCancel && (
          <button type="button" className="clear" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </form>
  );
}

/** First run, after the password: "Where are your pictures?" */
export function SetupScreen({ onDone }: { onDone: () => void }) {
  const setup = useQuery({ queryKey: ["library-setup"], queryFn: () => api<SetupPage>("/api/library/setup") });
  const [saved, setSaved] = useState<SetupPage | null>(null);
  const [error, setError] = useState("");
  const later = useMutation({ mutationFn: () => post("/api/library/setup/later"), onSuccess: onDone, onError: (e) => setError(e.message) });
  const scan = useMutation({
    mutationFn: () => post("/api/scan"),
    onSuccess: () => {
      navigate("processing"); // where the scan's progress shows
      onDone();
    },
    onError: (e) => setError(e.message),
  });

  return (
    <main className="setup-screen" data-testid="setup-screen">
      <span className="brand-mark">A</span>
      <h1>Where are your pictures?</h1>
      <p className="muted">
        Tell the board where your art library lives. It connects by itself whenever the NAS is on, and you can change this any time in
        Settings → Library.
      </p>
      {!setup.data && <p className={setup.isError ? "error" : "muted"}>{setup.isError ? setup.error.message : "Loading…"}</p>}
      {setup.data && !saved && <LocationForm setup={setup.data} onSaved={setSaved} />}
      {saved && (
        <div className="setup-done">
          <StateLine state={saved.state} />
          <p>
            {saved.state.state === "online"
              ? `Connected to ${saved.state.source}. The first scan puts every picture in the grid, then tagging starts in the background.`
              : "Saved. The board keeps trying to connect in the background, so you can carry on meanwhile."}
          </p>
          <div className="button-row">
            <button className="primary" disabled={scan.isPending || saved.state.state !== "online"} onClick={() => scan.mutate()}>
              Start the first scan
            </button>
            <button className="secondary" onClick={onDone}>
              Open the board
            </button>
          </div>
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {!saved && (
        <button className="link" onClick={() => later.mutate()} disabled={later.isPending}>
          Set up later
        </button>
      )}
    </main>
  );
}

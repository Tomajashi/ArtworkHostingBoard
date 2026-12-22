import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FormEvent, lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { api, authEvents, Config, post, setThumbSizes } from "./api";
import { DetailModal } from "./components/DetailModal";
import { Gallery, type OpenImage } from "./components/Gallery";
import { LibraryBanner, Unreachable } from "./components/LibraryStatus";
import { TagInput } from "./components/TagInput";
import { DeleteWatcher } from "./deleteJobs";
import { NoticeContext } from "./notice";
import { href, navigate, useRoute } from "./router";
import { loadSafePrefs, SafeContext, SafeMode, saveSafePrefs, syncSafeCookie } from "./safe";

const Characters = lazy(() => import("./views/Characters").then((m) => ({ default: m.Characters })));
const CharacterPage = lazy(() => import("./views/Characters").then((m) => ({ default: m.CharacterPage })));
const Collections = lazy(() => import("./views/Collections").then((m) => ({ default: m.Collections })));
const Duplicates = lazy(() => import("./views/Duplicates").then((m) => ({ default: m.Duplicates })));
const Processing = lazy(() => import("./views/Processing").then((m) => ({ default: m.Processing })));
const SeriesList = lazy(() => import("./views/Series").then((m) => ({ default: m.SeriesList })));
const SeriesPage = lazy(() => import("./views/Series").then((m) => ({ default: m.SeriesPage })));
const Settings = lazy(() => import("./views/Settings").then((m) => ({ default: m.Settings })));
const SetupScreen = lazy(() => import("./views/Setup").then((m) => ({ default: m.SetupScreen })));
const Tags = lazy(() => import("./views/Tags").then((m) => ({ default: m.Tags })));

const NAV: Array<[string, string]> = [
  ["library", "Library"],
  ["characters", "Characters"],
  ["tags", "Tags"],
  ["collections", "Collections"],
  ["series", "Series"],
  ["duplicates", "Duplicates"],
  ["processing", "Processing"],
  ["settings", "Settings"],
];

export default function App() {
  const qc = useQueryClient();
  const route = useRoute();
  const [notice, setNotice] = useState("");
  const [unauthorized, setUnauthorized] = useState(false);
  const [modal, setModal] = useState<{ id: number; ids: number[]; findSource?: boolean } | null>(null);
  const config = useQuery({ queryKey: ["config"], queryFn: () => api<Config>("/api/config"), staleTime: 60_000 });
  const [safeOverride, setSafeOverride] = useState<{ enabled: boolean; style: "hide" | "blur" } | null>(null);

  const safePrefs = useMemo(() => {
    if (safeOverride) return safeOverride;
    if (!config.data) return { enabled: false, style: "hide" as const };
    return loadSafePrefs({ enabled: config.data.safe_mode_default, style: config.data.safe_mode_style });
  }, [safeOverride, config.data]);

  useEffect(() => {
    const onUnauthorized = () => setUnauthorized(true);
    authEvents.addEventListener("unauthorized", onUnauthorized);
    return () => authEvents.removeEventListener("unauthorized", onUnauthorized);
  }, []);
  useEffect(() => {
    if (!config.data) return;
    setThumbSizes(config.data.thumb_size, config.data.preview_size);
    syncSafeCookie(safePrefs.enabled);
  }, [config.data, safePrefs.enabled]);
  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 6000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const safe: SafeMode = useMemo(
    () => ({
      enabled: safePrefs.enabled,
      style: safePrefs.style,
      ceiling: config.data?.safe_rating_ceiling ?? "sensitive",
      set: (patch) => {
        const next = { enabled: safePrefs.enabled, style: safePrefs.style, ...patch };
        setSafeOverride(next);
        saveSafePrefs(next);
      },
    }),
    [safePrefs, config.data],
  );

  const openImage = useCallback(
    (id: number, ids: number[] = [], opts: { findSource?: boolean } = {}) => setModal({ id, ids, ...opts }),
    [],
  );
  const { refetch: refetchConfig } = config;
  const retryConfig = useCallback(() => void refetchConfig(), [refetchConfig]);

  if (config.isLoading) return <main className="center">Connecting to library…</main>;
  if (config.isError) return <Unreachable message={config.error.message} retrying={config.isFetching} onRetry={retryConfig} />;
  const cfg = config.data!;
  if (cfg.auth_mode === "password" && (cfg.needs_setup || unauthorized)) {
    return (
      <Login
        setup={cfg.needs_setup}
        onDone={() => {
          setUnauthorized(false);
          void qc.invalidateQueries();
        }}
      />
    );
  }
  if (unauthorized && cfg.auth_mode === "proxy-header") {
    return <main className="center error">Not signed in at the reverse proxy.</main>;
  }
  if (cfg.library?.needs_setup) {
    return (
      <Suspense fallback={<main className="center muted">Loading…</main>}>
        <SetupScreen onDone={() => void qc.invalidateQueries()} />
      </Suspense>
    );
  }

  return (
    <NoticeContext.Provider value={setNotice}>
      <SafeContext.Provider value={safe}>
        <div className="app-shell">
          <header className="topbar">
            <a className="brand" href={href("library")}>
              <span className="brand-mark">A</span>
              <span>
                ARTWORK <b>BOARD</b>
              </span>
            </a>
            <nav>
              {NAV.map(([key, label]) => (
                <a key={key} className={route.view === key || (key === "characters" && route.view === "character") ? "nav active" : "nav"} href={href(key)}>
                  {label}
                </a>
              ))}
            </nav>
            <label className="safe-toggle" title={`Hide or blur anything rated above "${safe.ceiling}"`}>
              <input type="checkbox" checked={safe.enabled} onChange={(e) => safe.set({ enabled: e.target.checked })} />
              <span>Safe mode</span>
            </label>
          </header>
          <LibraryBanner initial={cfg.library} />
          <Suspense fallback={<main className="center muted">Loading…</main>}>
            {route.view === "library" && <Library query={route.params.get("q") ?? ""} onOpen={openImage} />}
            {route.view === "characters" && <Characters tab={route.sub} onOpen={(id) => openImage(id)} />}
            {route.view === "character" && <CharacterPage key={route.sub} id={Number(route.sub)} onOpen={(id) => openImage(id)} />}
            {route.view === "tags" && <Tags />}
            {route.view === "collections" && <Collections id={route.sub} onOpen={openImage} />}
            {route.view === "series" &&
              (route.sub ? <SeriesPage key={route.sub} id={Number(route.sub)} onOpen={openImage} /> : <SeriesList />)}
            {route.view === "duplicates" && <Duplicates tab={route.sub} onOpen={openImage} />}
            {route.view === "processing" && <Processing />}
            {route.view === "settings" && <Settings />}
          </Suspense>
          <DeleteWatcher />
          {notice && (
            <div className="toast" role="status" onClick={() => setNotice("")}>
              {notice} <b>×</b>
            </div>
          )}
          {modal && (
            <DetailModal
              id={modal.id}
              ids={modal.ids}
              findSource={modal.findSource}
              onClose={() => setModal(null)}
              onNavigate={(id) => setModal({ id, ids: modal.ids })}
              onDeleted={(gone) => {
                const at = modal.ids.indexOf(gone);
                const rest = modal.ids.filter((x) => x !== gone);
                const next = at >= 0 ? (rest[at] ?? rest[at - 1]) : undefined;
                setModal(next !== undefined ? { id: next, ids: rest } : null);
              }}
            />
          )}
        </div>
      </SafeContext.Provider>
    </NoticeContext.Provider>
  );
}

function Login({ setup, onDone }: { setup: boolean; onDone: () => void }) {
  const [error, setError] = useState("");
  const login = useMutation({
    mutationFn: (payload: { password: string; setup_token?: string }) =>
      post(setup ? "/api/setup" : "/api/login", payload),
    onSuccess: onDone,
    onError: (e) => setError(e.message),
  });
  return (
    <form
      className="login"
      onSubmit={(event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        const password = String(data.get("password"));
        if (setup && password !== String(data.get("confirm"))) {
          setError("The passwords do not match.");
          return;
        }
        const setup_token = setup ? String(data.get("setup_token") ?? "").trim() : undefined;
        login.mutate(setup ? { password, setup_token } : { password });
      }}
    >
      <h1>Artwork Board</h1>
      <p>{setup ? "First run: enter the setup code from the server logs and choose a password." : "Sign in to your private library."}</p>
      {setup && (
        <input
          name="setup_token"
          type="text"
          placeholder="Setup code (from server logs)"
          autoFocus
          required
          autoComplete="one-time-code"
        />
      )}
      <input name="password" type="password" placeholder="Password" autoFocus={!setup} required minLength={setup ? 8 : 1} autoComplete={setup ? "new-password" : "current-password"} />
      {setup && <input name="confirm" type="password" placeholder="Repeat password" required minLength={8} autoComplete="new-password" />}
      <button className="primary" disabled={login.isPending}>
        {setup ? "Set password" : "Sign in"}
      </button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}

const SORT_LABELS: Record<string, string> = {
  newest: "Newest file",
  oldest: "Oldest file",
  added: "Recently added",
  added_asc: "First added",
  size: "Largest",
  width: "Widest",
  name: "Path A–Z",
  random: "Random",
};

function Library({ query, onOpen }: { query: string; onOpen: OpenImage }) {
  const qc = useQueryClient();
  const [text, setText] = useState(query);
  useEffect(() => setText(query), [query]);
  const saved = useQuery({ queryKey: ["saved"], queryFn: () => api<Array<{ id: number; name: string; query: string }>>("/api/saved-searches") });
  const save = useMutation({
    mutationFn: (name: string) => post("/api/saved-searches", { name, query }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["saved"] }),
  });
  const sortMatch = query.match(/(?:^|\s)sort:(\S+)/);
  const sort = sortMatch?.[1] ?? "newest";
  const setSort = (value: string) => {
    const without = query.replace(/(?:^|\s)sort:\S+/, "").trim();
    navigate("library", "", { q: value === "newest" ? without || undefined : `${without} sort:${value}`.trim() });
  };
  const submit = (value: string) => navigate("library", "", { q: value.trim() || undefined });
  return (
    <section className="content">
      <div className="hero">
        <p className="eyebrow">YOUR COLLECTION</p>
        <h1>Find the right frame.</h1>
      </div>
      <form
        className="search-row"
        onSubmit={(event: FormEvent) => {
          event.preventDefault();
          submit(text);
        }}
      >
        <span className="search-icon">⌕</span>
        <TagInput value={text} onChange={setText} onSubmit={submit} placeholder="rem blue_hair -solo artist:foo rating:safe…" className="grow" ariaLabel="Search" />
        {text && (
          <button type="button" className="clear" onClick={() => { setText(""); submit(""); }}>
            Clear
          </button>
        )}
        <button className="primary">Search</button>
      </form>
      <div className="search-hint">
        <span>
          Try <code>character:rem</code> <code>artist:foo</code> <code>series:re:zero</code> <code>pages:yes</code> <code>(smile or laughing)</code>{" "}
          <code>characters:&gt;=2</code> <code>rating:safe</code> <code>folder:pixiv/2024</code> <code>date:&gt;2024-01-01</code>{" "}
          <code>size:&gt;1920x1080</code> <code>fav:true</code> <code>dup:true</code> <code>type:video</code> <code>source:found</code>
        </span>
        <span className="spacer" />
        <select value={SORT_LABELS[sort] ? sort : "newest"} onChange={(e) => setSort(e.target.value)} aria-label="Sort">
          {Object.entries(SORT_LABELS).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        {saved.data?.length ? (
          <select value="" onChange={(e) => e.target.value && submit(e.target.value)} aria-label="Saved searches">
            <option value="">Saved searches…</option>
            {saved.data.map((s) => (
              <option key={s.id} value={s.query}>
                {s.name}
              </option>
            ))}
          </select>
        ) : null}
        {query && (
          <button
            type="button"
            className="link"
            onClick={() => {
              const name = window.prompt("Name this search", query);
              if (name) save.mutate(name);
            }}
          >
            ☆ Save search
          </button>
        )}
      </div>
      <Gallery query={query} onOpen={onOpen} />
    </section>
  );
}

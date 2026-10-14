import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useWindowVirtualizer } from "@tanstack/react-virtual";
import { FormEvent, useEffect, useRef, useState } from "react";

type ImageItem = {
  id: number;
  path: string | null;
  width: number;
  height: number;
  rating: string;
  favorite: boolean;
  person_count: number;
};
type SearchPage = { items: ImageItem[]; total: number; next_cursor: string | null; parsed_warnings: string[] };
type TagRef = { id: number; name: string; category: string };
type Detail = ImageItem & {
  tags: Record<string, TagRef[]>;
  detections: Array<{ id: number; x: number; y: number; w: number; h: number; character: string | null }>;
  exif: Record<string, string>;
  paths: Array<{ path: string; flag: string }>;
};
type Cluster = {
  id: number;
  size: number;
  cohesion: number;
  suggested_name: string | null;
  sample_image_ids: number[];
  review_needed: number;
};
type Config = { auth_mode: string; safe_mode_default: boolean; safe_rating_ceiling: string };
type Suggestion = { name: string; category: string; usage: number; prefix: string; alias_of?: string };

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `${response.status} ${response.statusText}`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function App() {
  const [tab, setTab] = useState<"browse" | "characters" | "jobs">("browse");
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [active, setActive] = useState<number | null>(null);
  const [safe, setSafe] = useState(false);
  const [suggestOpen, setSuggestOpen] = useState(false);
  const [notice, setNotice] = useState("");
  const queryClient = useQueryClient();
  const config = useQuery({ queryKey: ["config"], queryFn: () => api<Config>("/api/config") });
  const lastTerm = query.trim().split(/\s+/).at(-1)?.replace(/^[+-]/, "").split(":").at(-1) ?? "";
  const suggestions = useQuery({
    queryKey: ["autocomplete", lastTerm],
    queryFn: () => api<Suggestion[]>(`/api/autocomplete?q=${encodeURIComponent(lastTerm)}&limit=8`),
    enabled: suggestOpen && lastTerm.length > 1,
  });

  useEffect(() => {
    if (config.data) setSafe(config.data.safe_mode_default);
  }, [config.data]);

  const login = useMutation({
    mutationFn: (password: string) => api("/api/login", { method: "POST", body: JSON.stringify({ password }) }),
    onSuccess: () => {
      sessionStorage.setItem("board-login", "1");
      void queryClient.invalidateQueries();
    },
    onError: (error) => setNotice(error.message),
  });

  if (config.isLoading) return <main className="center">Connecting to library…</main>;
  if (config.isError) return <main className="center error">API unavailable: {config.error.message}</main>;
  if (config.data?.auth_mode === "password" && !sessionStorage.getItem("board-login")) {
    return <form className="login" onSubmit={(event) => {
      event.preventDefault();
      const data = new FormData(event.currentTarget);
      login.mutate(String(data.get("password")));
    }}>
      <h1>Artwork Board</h1><p>Sign in to your private library.</p>
      <input name="password" type="password" placeholder="Password" autoFocus required />
      <button className="primary">Sign in</button>{notice && <p className="error">{notice}</p>}
    </form>;
  }

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#" onClick={(event) => { event.preventDefault(); setTab("browse"); }}>
        <span className="brand-mark">A</span><span>ARTWORK <b>BOARD</b></span>
      </a>
      <nav>
        {(["browse", "characters", "jobs"] as const).map((key) =>
          <button key={key} className={tab === key ? "nav active" : "nav"} onClick={() => setTab(key)}>
            {key === "browse" ? "Library" : key === "characters" ? "Characters" : "Processing"}
          </button>)}
      </nav>
      <label className="safe-toggle"><input type="checkbox" checked={safe} onChange={(e) => setSafe(e.target.checked)} /> Safe mode</label>
    </header>
    {tab === "browse" && <section className="content">
      <div className="hero"><div><p className="eyebrow">YOUR COLLECTION</p><h1>Find the right frame.</h1>
        <p>Search tags, artists, characters and more using booru-style queries.</p></div></div>
      <div className="search-wrap"><form className="search-row" onSubmit={(event: FormEvent) => { event.preventDefault(); setSubmitted(query); setSuggestOpen(false); }}>
        <span className="search-icon">⌕</span>
        <input value={query} onFocus={() => setSuggestOpen(true)} onBlur={() => window.setTimeout(() => setSuggestOpen(false), 150)} onChange={(e) => setQuery(e.target.value)} placeholder="rem blue_hair -solo artist:foo…" />
        {query && <button type="button" className="clear" onClick={() => { setQuery(""); setSubmitted(""); }}>Clear</button>}
        <button className="primary">Search</button>
      </form>
      {suggestOpen && !!suggestions.data?.length && <div className="suggestions">{suggestions.data.map((item) =>
        <button type="button" key={`${item.category}-${item.name}`} onMouseDown={(event) => event.preventDefault()} onClick={() => {
          const words = query.trimEnd().split(/\s+/);
          const prior = words.slice(0, -1).join(" ");
          const replacement = `${item.prefix || ""}${item.name}`;
          setQuery(`${prior ? `${prior} ` : ""}${replacement} `);
        }}><span>{item.prefix}{item.name}</span><small>{item.alias_of ? `alias for ${item.alias_of}` : item.category}</small></button>)}</div>}</div>
      <div className="search-hint">Try <code>character:rem</code>, <code>artist:foo</code>, <code>rating:safe</code> or <code>(smile or laughing)</code></div>
      <Gallery query={submitted} safe={safe} onOpen={setActive} />
    </section>}
    {tab === "characters" && <Characters onOpen={setActive} onNotice={setNotice} />}
    {tab === "jobs" && <Jobs onNotice={setNotice} />}
    {notice && <div className="toast" onClick={() => setNotice("")}>{notice} <b>×</b></div>}
    {active !== null && <DetailModal id={active} onClose={() => setActive(null)} onNotice={setNotice} />}
  </div>;
}

function Gallery({ query, safe, onOpen }: { query: string; safe: boolean; onOpen: (id: number) => void }) {
  const sentinel = useRef<HTMLDivElement>(null);
  const [columns, setColumns] = useState(() => columnCount(window.innerWidth));
  const search = useInfiniteQuery({
    queryKey: ["search", query, safe],
    queryFn: ({ pageParam }) => api<SearchPage>(`/api/search?q=${encodeURIComponent(query)}&limit=60&rating=${safe ? "sensitive" : "all"}${pageParam ? `&cursor=${encodeURIComponent(pageParam)}` : ""}`),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor,
  });
  useEffect(() => {
    if (!sentinel.current) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries[0].isIntersecting && search.hasNextPage && !search.isFetchingNextPage) void search.fetchNextPage();
    }, { rootMargin: "700px" });
    observer.observe(sentinel.current);
    return () => observer.disconnect();
  }, [search.hasNextPage, search.isFetchingNextPage, search.fetchNextPage]);

  const images = search.data?.pages.flatMap((page) => page.items) ?? [];
  const rows: ImageItem[][] = [];
  for (let i = 0; i < images.length; i += columns) rows.push(images.slice(i, i + columns));
  const virtualizer = useWindowVirtualizer({
    count: rows.length,
    estimateSize: () => 280,
    overscan: 5,
  });
  const virtualRows = virtualizer.getVirtualItems();
  useEffect(() => {
    const resize = () => setColumns(columnCount(window.innerWidth));
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  return <div>
    <div className="results-line"><b>{search.data?.pages[0]?.total ?? "—"}</b> works
      {search.data?.pages[0]?.parsed_warnings.map((warning) => <span className="warning" key={warning}>{warning}</span>)}
    </div>
    {search.isError && <p className="error">{search.error.message}</p>}
    {!search.isLoading && !images.length && <div className="empty"><span>✳</span><h2>No art found yet</h2><p>Run a scan to add files from your library.</p></div>}
    <div className="gallery-virtual">
      <div style={{ height: virtualRows[0]?.start ?? 0 }} />
      {virtualRows.map((virtualRow) => <div className="gallery-row" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }} key={virtualRow.key} ref={virtualizer.measureElement} data-index={virtualRow.index}>
        {rows[virtualRow.index].map((image) =>
          <button className="art-card" key={image.id} onClick={() => onOpen(image.id)} title={image.path ?? `Image ${image.id}`}>
            <img loading="lazy" src={`/thumbs/${image.id}/256`} alt="" />
            <span className="image-meta"><span>#{image.id}</span><span>{image.person_count ? `♙ ${image.person_count}` : ""}{image.favorite ? " ★" : ""}</span></span>
            {safe && ["questionable", "explicit"].includes(image.rating) && <span className="blur-cover">Sensitive</span>}
          </button>)}
      </div>)}
      <div style={{ height: Math.max(0, virtualizer.getTotalSize() - (virtualRows.at(-1)?.end ?? 0)) }} />
    </div>
    <div ref={sentinel} className="sentinel">{search.isFetchingNextPage ? "Loading more…" : search.hasNextPage ? "" : images.length ? "You’re all caught up." : ""}</div>
  </div>;
}

function columnCount(width: number): number {
  if (width < 480) return 2;
  if (width < 760) return 3;
  if (width < 1050) return 4;
  if (width < 1400) return 5;
  return 6;
}

function Characters({ onOpen, onNotice }: { onOpen: (id: number) => void; onNotice: (text: string) => void }) {
  const qc = useQueryClient();
  const clusters = useQuery({ queryKey: ["clusters"], queryFn: () => api<{ total: number; items: Cluster[] }>("/api/clusters?state=new&limit=100") });
  const name = useMutation({
    mutationFn: ({ id, text }: { id: number; text: string }) => api(`/api/clusters/${id}/name`, { method: "POST", body: JSON.stringify({ name: text, create_alias: true }) }),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["clusters"] }); onNotice("Character named and detections linked."); },
    onError: (error) => onNotice(error.message),
  });
  const ignore = useMutation({
    mutationFn: (id: number) => api(`/api/clusters/${id}/ignore`, { method: "POST" }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["clusters"] }),
    onError: (error) => onNotice(error.message),
  });
  return <section className="content">
    <div className="section-heading"><div><p className="eyebrow">REVIEW INBOX</p><h1>Unknown characters</h1>
      <p>Name a cluster once; the character tag will propagate to its images.</p></div>
      <span className="count-pill">{clusters.data?.total ?? "…"} clusters</span></div>
    {clusters.isError && <p className="error">{clusters.error.message}</p>}
    {!clusters.isLoading && !clusters.data?.items.length && <div className="empty"><span>✳</span><h2>Inbox is clear</h2><p>Once detections are embedded and clustered, they will appear here.</p></div>}
    <div className="cluster-list">{clusters.data?.items.map((cluster) =>
      <article className="cluster-card" key={cluster.id}>
        <div className="cluster-head"><div><span className="eyebrow">CLUSTER {cluster.id}</span><h2>{cluster.suggested_name || "Unidentified character"}</h2></div>
          <span className="cluster-stat">{cluster.size} detections · {(cluster.cohesion * 100).toFixed(0)}% cohesion{cluster.review_needed ? " · review" : ""}</span></div>
        <div className="cluster-samples">{cluster.sample_image_ids.map((id) => <button key={id} onClick={() => onOpen(id)}><img loading="lazy" src={`/thumbs/${id}/256`} alt={`Image ${id}`} /></button>)}</div>
        <div className="cluster-actions"><form onSubmit={(event) => {
          event.preventDefault();
          const value = new FormData(event.currentTarget).get("name");
          if (typeof value === "string" && value.trim()) name.mutate({ id: cluster.id, text: value.trim() });
        }}><input name="name" placeholder={cluster.suggested_name || "Character name"} required />
          <button className="primary" disabled={name.isPending}>Name character</button></form>
          <button className="secondary" onClick={() => ignore.mutate(cluster.id)}>Ignore</button>
        </div>
      </article>)}</div>
  </section>;
}

function Jobs({ onNotice }: { onNotice: (text: string) => void }) {
  const qc = useQueryClient();
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: () => api<{ items: Array<{ id: number; type: string; status: string; attempts: number; error: string | null; progress_done: number; progress_total: number; eta_seconds: number | null }> }>("/api/queue?limit=100"), refetchInterval: 5000 });
  const stats = useQuery({ queryKey: ["stats"], queryFn: () => api<Record<string, unknown>>("/api/stats"), refetchInterval: 10_000 });
  const trigger = useMutation({
    mutationFn: (path: string) => api(path, { method: "POST" }),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["jobs"] }); onNotice("Job queued."); },
    onError: (error) => onNotice(error.message),
  });
  const pause = useMutation({
    mutationFn: (path: string) => api(path, { method: "POST" }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["stats"] }),
    onError: (error) => onNotice(error.message),
  });
  return <section className="content">
    <div className="section-heading"><div><p className="eyebrow">PIPELINE</p><h1>Processing</h1><p>Jobs continue in the separate worker process.</p></div>
      <button className="secondary" onClick={() => pause.mutate((stats.data?.worker_paused ? "/api/queue/resume" : "/api/queue/pause"))}>{stats.data?.worker_paused ? "Resume queue" : "Pause queue"}</button></div>
    <div className="job-toolbar">
      {[["/api/scan", "Scan library"], ["/api/backfill", "Backfill missing"], ["/api/cluster", "Cluster characters"], ["/api/export", "Export"]].map(([path, label]) =>
        <button key={path} className="secondary" disabled={trigger.isPending} onClick={() => trigger.mutate(path)}>{label}</button>)}
    </div>
    <div className="job-list">{jobs.data?.items.map((job) => <article className="job-row" key={job.id}>
      <div className={`job-dot ${job.status}`} /><div className="job-info"><b>{job.type}</b><small>Job #{job.id} · attempt {job.attempts}{job.eta_seconds ? ` · ~${Math.ceil(job.eta_seconds)}s remaining` : ""}</small>
        {job.error && <small className="error">{job.error}</small>}</div><span className={`status ${job.status}`}>{job.status}</span>
      <progress value={job.progress_done} max={job.progress_total || 1} />
    </article>)}</div>
    {jobs.isError && <p className="error">{jobs.error.message}</p>}
  </section>;
}

function DetailModal({ id, onClose, onNotice }: { id: number; onClose: () => void; onNotice: (text: string) => void }) {
  const qc = useQueryClient();
  const detail = useQuery({ queryKey: ["image", id], queryFn: () => api<Detail>(`/api/images/${id}`) });
  const favorite = useMutation({
    mutationFn: () => api(`/api/images/${id}/favorite`, { method: "POST" }),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["image", id] }); void qc.invalidateQueries({ queryKey: ["search"] }); },
    onError: (error) => onNotice(error.message),
  });
  const addTag = useMutation({
    mutationFn: (name: string) => api(`/api/images/${id}/tags`, { method: "POST", body: JSON.stringify({ name, category: "general" }) }),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["image", id] }); onNotice("Tag added."); },
    onError: (error) => onNotice(error.message),
  });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return <div className="modal-backdrop" onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section className="detail-modal">
      <button className="modal-close" onClick={onClose}>×</button>
      {detail.isLoading && <div className="center">Loading image…</div>}
      {detail.isError && <p className="error">{detail.error.message}</p>}
      {detail.data && <><div className="detail-image-wrap">
        <img className="detail-image" src={`/thumbs/${id}/1280`} alt={`Artwork ${id}`} />
        {detail.data.detections.map((detection) => <div key={detection.id} className="bbox" style={{ left: `${detection.x * 100}%`, top: `${detection.y * 100}%`, width: `${detection.w * 100}%`, height: `${detection.h * 100}%` }} title={detection.character || `Detection ${detection.id}`} />)}
      </div><aside className="detail-info"><p className="eyebrow">IMAGE #{id}</p><h2>{detail.data.path?.split(/[\\/]/).pop() || `Artwork ${id}`}</h2>
        <p>{detail.data.width} × {detail.data.height} · {detail.data.rating} · {detail.data.person_count} detections</p>
        <button className="secondary" onClick={() => favorite.mutate()}>{detail.data.favorite ? "★ Favorited" : "☆ Favorite"}</button>
        <form className="add-tag" onSubmit={(event) => { event.preventDefault(); const input = event.currentTarget.elements.namedItem("tag") as HTMLInputElement; if (input.value.trim()) addTag.mutate(input.value.trim()); input.value = ""; }}>
          <input name="tag" placeholder="Add a tag" /><button className="primary">Add</button></form>
        <div className="tag-groups">{Object.entries(detail.data.tags).map(([category, tags]) => <div key={category}><h3>{category}</h3><div className="tag-cloud">{tags.map((tag) => <a href="#" key={tag.id} onClick={(e) => { e.preventDefault(); onClose(); }}>{tag.name.replaceAll("_", " ")}</a>)}</div></div>)}</div>
        <details><summary>File details</summary><p>{detail.data.path}</p><pre>{JSON.stringify(detail.data.exif, null, 2)}</pre></details>
      </aside></>}
    </section>
  </div>;
}

export default App;

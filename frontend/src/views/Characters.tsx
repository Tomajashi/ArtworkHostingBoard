import { InfiniteData, QueryClient, useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { api, Character, ClusterDetail, ClusterItem, cropUrl, ImageItem, InboxItem, Job, post, pretty, ratingAbove, thumbUrl } from "../api";
import { DeleteDialog } from "../components/DeleteDialog";
import { useModalFocusTrap } from "../components/Modal";
import { FindSourcesButton } from "../components/SauceNao";
import { TagInput } from "../components/TagInput";
import { useNotice } from "../notice";
import { noShiftTextSelect, useRangeSelect } from "../rangeSelect";
import { useSafeMode } from "../safe";
import { href, navigate, searchFor } from "../router";
import { useDebouncedValue } from "../useDebounce";

type Tab = "inbox" | "review" | "named" | "ignored";

const CHARACTER_KEYS = ["clusters", "cluster", "inbox", "inbox-stats", "characters", "search", "image", "character"];

function invalidateAll(qc: QueryClient) {
  for (const key of CHARACTER_KEYS) void qc.invalidateQueries({ queryKey: [key] });
}

function useInvalidate() {
  const qc = useQueryClient();
  return () => invalidateAll(qc);
}

type ReviewPage = { total: number; items: InboxItem[] };
const REVIEW_KEY = ["inbox", "review"];
const DECISION_KEY = ["review-decision"];
let refreshTimer: number | undefined;

/** Refresh the character lists once the reviewer pauses, not after every click. */
function refreshWhenIdle(qc: QueryClient) {
  window.clearTimeout(refreshTimer);
  refreshTimer = window.setTimeout(() => {
    if (qc.isMutating({ mutationKey: DECISION_KEY })) return refreshWhenIdle(qc);
    invalidateAll(qc);
  }, 1200);
}

/** Take cards off the review list straight away; the server catches up behind them. */
async function dropCards(qc: QueryClient, keep: (item: InboxItem) => boolean) {
  await qc.cancelQueries({ queryKey: REVIEW_KEY }); // an older list must not put them back
  qc.setQueryData<ReviewPage>(REVIEW_KEY, (page) => {
    if (!page) return page;
    const items = page.items.filter(keep);
    return { ...page, items, total: Math.max(0, page.total - (page.items.length - items.length)) };
  });
}

export function Characters({ tab, onOpen }: { tab: string; onOpen: (id: number) => void }) {
  const current = (["inbox", "review", "named", "ignored"].includes(tab) ? tab : "inbox") as Tab;
  const stats = useQuery({
    queryKey: ["inbox-stats"],
    queryFn: () => api<{ suggested: number; unclustered: number; clusters_new: number; characters: number }>("/api/inbox/stats"),
    refetchInterval: 15_000,
  });
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">CHARACTERS</p>
          <h1>Who is in your art?</h1>
          <p>Name a cluster once and every image it appears in is tagged. Corrections are never undone by re-clustering.</p>
        </div>
      </div>
      <div className="tabs">
        <a className={current === "inbox" ? "active" : ""} href={href("characters", "inbox")}>
          Inbox <span className="count">{stats.data?.clusters_new ?? "…"}</span>
        </a>
        <a className={current === "review" ? "active" : ""} href={href("characters", "review")}>
          Needs review <span className="count">{stats.data?.suggested ?? "…"}</span>
        </a>
        <a className={current === "named" ? "active" : ""} href={href("characters", "named")}>
          Characters <span className="count">{stats.data?.characters ?? "…"}</span>
        </a>
        <a className={current === "ignored" ? "active" : ""} href={href("characters", "ignored")}>
          Ignored
        </a>
        <span className="muted tab-note">{stats.data ? `${stats.data.unclustered.toLocaleString()} crops waiting for the next clustering pass` : ""}</span>
      </div>
      {current === "inbox" && <ClusterList state="new" onOpen={onOpen} />}
      {current === "ignored" && <ClusterList state="ignored" onOpen={onOpen} />}
      {current === "review" && <ReviewQueue onOpen={onOpen} />}
      {current === "named" && <CharacterList onOpen={onOpen} />}
    </section>
  );
}

// --------------------------------------------------------------------------- clusters

function ClusterList({ state, onOpen }: { state: "new" | "ignored"; onOpen: (id: number) => void }) {
  const [q, setQ] = useState("");
  const debouncedQ = useDebouncedValue(q, 200);
  const [minSize, setMinSize] = useState<number | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const notice = useNotice();
  const invalidate = useInvalidate();
  const PAGE = 60;
  const clusters = useInfiniteQuery({
    queryKey: ["clusters", state, debouncedQ, minSize],
    queryFn: ({ pageParam, signal }) =>
      api<{ total: number; offset: number; min_size: number; items: ClusterItem[] }>(
        `/api/clusters?state=${state}&limit=${PAGE}&offset=${pageParam}&q=${encodeURIComponent(debouncedQ)}${minSize ? `&min_size=${minSize}` : ""}`,
        { signal },
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => {
      const next = (last.offset ?? 0) + last.items.length;
      return next < last.total ? next : undefined;
    },
  });
  const firstPage = clusters.data?.pages[0];
  const allClusters = clusters.data?.pages.flatMap((p) => p.items) ?? [];
  const recluster = useMutation({
    mutationFn: (full: boolean) => post(`/api/characters/recluster?full=${full}`),
    onSuccess: () => notice("Clustering queued; new clusters appear here when the worker finishes."),
    onError: (e) => notice(e.message),
  });
  return (
    <>
      <div className="toolbar">
        <input placeholder="Filter by suggested name…" value={q} onChange={(e) => setQ(e.target.value)} />
        <label className="muted">
          hide clusters smaller than{" "}
          <input
            type="number"
            min={1}
            className="num"
            value={minSize ?? firstPage?.min_size ?? 3}
            onChange={(e) => setMinSize(Number(e.target.value) || 1)}
          />
        </label>
        <span className="spacer" />
        {state === "new" && (
          <>
            <button className="secondary" onClick={() => recluster.mutate(false)}>
              Cluster new crops
            </button>
            <button
              className="secondary"
              onClick={() => window.confirm("Dissolve all unnamed clusters and cluster again? Named characters are kept.") && recluster.mutate(true)}
            >
              Re-cluster unnamed
            </button>
          </>
        )}
        <span className="count-pill">{firstPage?.total ?? "…"} clusters</span>
      </div>
      {clusters.isError && <p className="error">{clusters.error.message}</p>}
      {!clusters.isLoading && !allClusters.length && (
        <div className="empty">
          <span>✳</span>
          <h2>{state === "new" ? "Inbox is clear" : "Nothing ignored"}</h2>
          <p>{state === "new" ? "New clusters appear after images are detected, embedded and clustered (see Processing)." : ""}</p>
        </div>
      )}
      <div className="cluster-list">
        {allClusters.map((cluster) => (
          <ClusterCard key={cluster.id} cluster={cluster} onExpand={() => setOpen(cluster.id)} onChanged={invalidate} />
        ))}
      </div>
      {clusters.hasNextPage && (
        <div className="center">
          <button className="secondary" disabled={clusters.isFetchingNextPage} onClick={() => void clusters.fetchNextPage()}>
            {clusters.isFetchingNextPage ? "Loading…" : "Show more clusters"}
          </button>
        </div>
      )}
      {open !== null && <ClusterModal id={open} onClose={() => setOpen(null)} onOpenImage={onOpen} />}
    </>
  );
}

function ClusterCard({ cluster, onExpand, onChanged }: { cluster: ClusterItem; onExpand: () => void; onChanged: () => void }) {
  const notice = useNotice();
  const safe = useSafeMode();
  const [name, setName] = useState("");
  const [series, setSeries] = useState("");
  const [mode, setMode] = useState<"name" | "merge">("name");
  const act = useMutation({
    mutationFn: (fn: () => Promise<unknown>) => fn(),
    onSuccess: onChanged,
    onError: (e) => notice(e.message),
  });
  const suggestion = cluster.suggested_name;
  const postName = async (value: string) => {
    const r = await post<{ confirmed: number; tag: { name: string } }>(`/api/clusters/${cluster.id}/name`, {
      name: value,
      series: series.trim() || undefined,
      create_alias: true,
    });
    notice(`Named ${pretty(r.tag.name)}: ${r.confirmed} detection(s) tagged.`);
  };
  const nameIt = (value: string) => act.mutate(() => postName(value));
  const mergeInto = (value: string) =>
    act.mutate(async () => {
      const target = await api<{ items: ClusterItem[] }>(`/api/clusters?state=all&min_size=1&q=${encodeURIComponent(value)}&limit=5`);
      const canonical = value.trim().toLowerCase().replaceAll(" ", "_");
      const named = target.items.find(
        (c) =>
          c.id !== cluster.id &&
          (c.named_tag?.toLowerCase() === canonical || c.suggested_name?.toLowerCase() === canonical),
      );
      if (!named) {
        // no cluster yet: naming with an existing character's name merges into that character
        await postName(value);
        return;
      }
      await post(`/api/clusters/${cluster.id}/merge?into=${named.id}`);
      notice(`Merged into ${named.named_tag ? pretty(named.named_tag) : `cluster ${named.id}`}.`);
    });
  return (
    <article className="cluster-card" data-testid="cluster-card">
      <div className="cluster-head">
        <div>
          <span className="eyebrow">CLUSTER {cluster.id}</span>
          <h2>{cluster.named_tag ? pretty(cluster.named_tag) : suggestion ? `${pretty(suggestion)}?` : "Unidentified character"}</h2>
        </div>
        <span className="cluster-stat">
          {cluster.size} crops · {cluster.image_count} images
          <br />
          {cluster.cohesion != null ? `${(cluster.cohesion * 100).toFixed(0)}% cohesion` : ""}
          {cluster.suggested_score ? ` · ${(cluster.suggested_score * 100).toFixed(0)}% agree` : ""}
          {cluster.review_needed ? " · low-quality embedder" : ""}
        </span>
      </div>
      <button className="cluster-samples" onClick={onExpand} title="Open the cluster to split or reject crops">
        {cluster.samples.map((s) => (
          <img key={s.detection_id} loading="lazy" src={cropUrl(s.image_id, s.detection_id)} alt="" className={safe.enabled ? "blurred" : ""} />
        ))}
        <span className="more">open ›</span>
      </button>
      {cluster.state === "ignored" ? (
        <div className="cluster-actions">
          <button className="secondary" onClick={() => act.mutate(() => post(`/api/clusters/${cluster.id}/unignore`))}>
            Restore
          </button>
        </div>
      ) : (
        <>
          <div className="segmented">
            <button className={mode === "name" ? "on" : ""} onClick={() => setMode("name")}>
              Name
            </button>
            <button className={mode === "merge" ? "on" : ""} onClick={() => setMode("merge")}>
              Same as…
            </button>
          </div>
          <form
            className="cluster-actions"
            onSubmit={(event) => {
              event.preventDefault();
              const value = (name || suggestion || "").trim();
              if (!value) return;
              if (mode === "name") nameIt(value);
              else void mergeInto(value);
            }}
          >
            <TagInput
              value={name}
              onChange={setName}
              single
              category="character"
              placeholder={mode === "name" ? suggestion ? pretty(suggestion) : "Character name" : "existing character or cluster"}
              ariaLabel={`Name for cluster ${cluster.id}`}
            />
            {mode === "name" && <input className="series" placeholder="series (optional)" value={series} onChange={(e) => setSeries(e.target.value)} />}
            <button className="primary" disabled={act.isPending || !(name || suggestion)}>
              {mode === "name" ? (name || !suggestion ? "Name" : "Accept") : "Merge"}
            </button>
            <button type="button" className="secondary" onClick={() => act.mutate(() => post(`/api/clusters/${cluster.id}/ignore`))}>
              Ignore
            </button>
          </form>
        </>
      )}
    </article>
  );
}

function ClusterModal({ id, onClose, onOpenImage }: { id: number; onClose: () => void; onOpenImage: (id: number) => void }) {
  const notice = useNotice();
  const safe = useSafeMode();
  const invalidate = useInvalidate();
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const detail = useQuery({ queryKey: ["cluster", id], queryFn: () => api<ClusterDetail>(`/api/clusters/${id}`) });
  const split = useMutation({
    mutationFn: (body: { action: string; name?: string }) =>
      post<{ moved: number; new_cluster: number | null }>(`/api/clusters/${id}/split`, { detection_ids: [...picked], ...body }),
    onSuccess: (r, body) => {
      notice(
        body.action === "reject"
          ? `${r.moved} crop(s) marked as not a character.`
          : body.action === "unassign"
            ? `${r.moved} crop(s) sent back to the pool.`
            : `${r.moved} crop(s) moved to new cluster ${r.new_cluster}.`,
      );
      setPicked(new Set());
      invalidate();
    },
    onError: (e) => notice(e.message),
  });
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef, onClose);
  const live = detail.data?.detections.filter((d) => d.status !== "rejected" && d.status !== "ignored") ?? [];
  const pick = useRangeSelect(live.map((d) => d.id), picked, setPicked);
  return (
    <div className="modal-backdrop" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <section className="panel-modal" ref={dialogRef} role="dialog" aria-modal="true" aria-label={`Cluster ${id}`}>
        <button className="modal-close" onClick={onClose} aria-label="Close">
          ×
        </button>
        <h2>
          Cluster {id} {detail.data?.named_tag ? `· ${pretty(detail.data.named_tag)}` : ""}
        </h2>
        <p className="muted">Select the crops that do not belong (Shift-click selects everything in between), then move or reject them. Double-click a crop to open its image.</p>
        <div className="crop-grid" onMouseDown={noShiftTextSelect}>
          {live.map((d) => (
            <button
              key={d.id}
              className={`crop${picked.has(d.id) ? " picked" : ""} s-${d.status}`}
              onClick={(e) => pick(d.id, e.shiftKey)}
              onDoubleClick={() => onOpenImage(d.image_id)}
              title={`${d.status}${d.confidence ? ` · ${(d.confidence * 100).toFixed(0)}%` : ""}`}
            >
              <img loading="lazy" src={cropUrl(d.image_id, d.id)} alt="" className={safe.enabled ? "blurred" : ""} />
              {picked.has(d.id) && <span className="check on">✓</span>}
            </button>
          ))}
        </div>
        <div className="sticky-actions">
          <b>{picked.size} selected</b>
          <button className="secondary" disabled={!picked.size} onClick={() => split.mutate({ action: "new_cluster" })}>
            Move to new cluster
          </button>
          <button
            className="secondary"
            disabled={!picked.size}
            onClick={() => {
              const name = window.prompt("Character name for the selected crops");
              if (name) split.mutate({ action: "new_cluster", name });
            }}
          >
            Move & name…
          </button>
          <button className="secondary" disabled={!picked.size} onClick={() => split.mutate({ action: "unassign" })}>
            Back to pool
          </button>
          <button className="secondary danger" disabled={!picked.size} onClick={() => split.mutate({ action: "reject" })}>
            Not a character
          </button>
        </div>
      </section>
    </div>
  );
}

// --------------------------------------------------------------------------- review queue

const JOB_FINISHED = ["done", "failed", "cancelled"];

/** What a re-check changed, from the number of suggestions before and after it. */
export function recheckSummary(before: number, after: number): string {
  if (after < before) return `Re-checked: ${before - after} left the queue (now certain, or no longer a match); ${after} still need review.`;
  if (after > before) return `Re-checked: ${after - before} more now need review (${after} in all).`;
  return `Re-checked: the same ${after} still need review, with up-to-date characters and confidence.`;
}

/**
 * "↻ Re-check": match every suggestion again against the characters as they are now (after
 * confirming, naming or merging), then refresh the queue and say what changed.
 */
function RecheckButton() {
  const qc = useQueryClient();
  const notice = useNotice();
  const [running, setRunning] = useState<{ jobId: number; before: number } | null>(null);
  const job = useQuery({
    queryKey: ["recheck-job", running?.jobId],
    queryFn: () => api<Job>(`/api/jobs/${running!.jobId}`),
    enabled: running !== null,
    refetchInterval: (query) =>
      query.state.status === "error" || (query.state.data && JOB_FINISHED.includes(query.state.data.status))
        ? false
        : 1500,
  });
  useEffect(() => {
    if (!running || !job.isError) return;
    setRunning(null);
    notice(job.error?.message || "Could not check re-check job status.");
  }, [job.isError, job.error, running, notice]);
  const start = useMutation({
    mutationFn: () => post<{ job_id: number | null; suggested: number }>("/api/inbox/recheck"),
    onSuccess: (r) => (r.job_id ? setRunning({ jobId: r.job_id, before: r.suggested }) : notice("Nothing to re-check.")),
    onError: (e) => notice(e.message),
  });
  useEffect(() => {
    const done = job.data;
    if (!running || !done || done.id !== running.jobId || !JOB_FINISHED.includes(done.status)) return;
    const { before } = running;
    setRunning(null);
    if (done.status !== "done") {
      notice(`The re-check did not finish: ${done.error || done.status}`);
      return;
    }
    void (async () => {
      await qc.invalidateQueries({ queryKey: REVIEW_KEY }); // waits for the fresh list
      invalidateAll(qc);
      notice(recheckSummary(before, qc.getQueryData<ReviewPage>(REVIEW_KEY)?.total ?? 0));
    })();
  }, [job.data, running, qc, notice]);

  const state = job.data?.id === running?.jobId ? job.data?.status : undefined;
  const label = !running ? "↻ Re-check" : state === "running" ? "Re-checking…" : "Queued…";
  return (
    <button
      className="secondary"
      disabled={start.isPending || running !== null}
      onClick={() => start.mutate()}
      title={
        running && state !== "running"
          ? "Waiting for the worker to pick it up"
          : "Match every suggestion again against your characters as they are now, e.g. after confirming or naming more. Reads no pictures."
      }
    >
      {label}
    </button>
  );
}

function ReviewQueue({ onOpen }: { onOpen: (id: number) => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const invalidate = useInvalidate();
  const [threshold, setThreshold] = useState(0.9);
  const [deleting, setDeleting] = useState<number | null>(null);
  const inbox = useQuery({
    queryKey: REVIEW_KEY,
    queryFn: () => api<ReviewPage>("/api/inbox?status=review&limit=60"),
  });
  const decide = useMutation({
    mutationKey: DECISION_KEY,
    scope: { id: "review-decision" }, // one at a time, in click order: they share clusters
    mutationFn: ({ id, body }: { id: number; body: Record<string, unknown> }) => post(`/api/detections/${id}/decision`, body),
    onMutate: ({ id }) => dropCards(qc, (item) => item.detection.id !== id),
    onError: (e) => {
      notice(e.message);
      invalidate(); // bring the card back
    },
    onSettled: () => refreshWhenIdle(qc),
  });
  const bulk = useMutation({
    mutationFn: () => post<{ accepted: number }>("/api/inbox/accept", { min_confidence: threshold }),
    onSuccess: (r) => {
      notice(`Accepted ${r.accepted} suggestion(s).`);
      invalidate();
    },
  });
  return (
    <>
      <div className="toolbar">
        <span className="muted">Most ambiguous first. Suggestions are not searchable until accepted.</span>
        <span className="spacer" />
        <RecheckButton />
        <label className="muted">
          accept all ≥{" "}
          <input type="number" className="num" min={0.5} max={1} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
        </label>
        <button className="primary" disabled={bulk.isPending} onClick={() => bulk.mutate()}>
          Bulk accept
        </button>
      </div>
      {!inbox.isLoading && !inbox.data?.items.length && (
        <div className="empty">
          <span>✓</span>
          <h2>Nothing to review</h2>
          <p>New images that look like a known character but are not certain land here.</p>
        </div>
      )}
      <div className="review-grid">
        {inbox.data?.items.map((item) => (
          <ReviewCard
            key={item.detection.id}
            item={item}
            onOpen={onOpen}
            onDecide={(body) => decide.mutate({ id: item.detection.id, body })}
            onDelete={() => setDeleting(item.detection.image_id)}
          />
        ))}
      </div>
      {deleting !== null && (
        <DeleteDialog
          ids={[deleting]}
          onCancel={() => setDeleting(null)}
          onDone={() => {
            void dropCards(qc, (item) => item.detection.image_id !== deleting);
            setDeleting(null);
          }}
        />
      )}
    </>
  );
}

function ReviewCard({
  item,
  onOpen,
  onDecide,
  onDelete,
}: {
  item: InboxItem;
  onOpen: (id: number) => void;
  onDecide: (body: Record<string, unknown>) => void;
  onDelete: () => void;
}) {
  const safe = useSafeMode();
  const [name, setName] = useState("");
  const d = item.detection;
  const hidden = safe.enabled && ratingAbove(item.image.rating, safe.ceiling);
  const hideImg = hidden && safe.style === "hide";
  return (
    <article className="review-card" data-testid="review-card">
      <button className="review-crop" onClick={() => onOpen(d.image_id)}>
        {hideImg ? (
          <span className="blur-cover">{item.image.rating}</span>
        ) : (
          <img loading="lazy" src={cropUrl(d.image_id, d.id)} alt="" className={hidden ? "blurred" : ""} />
        )}
      </button>
      <div className="review-body">
        <b>{d.character ? pretty(d.character) : "?"}</b>
        <small className="muted">match {((d.confidence ?? 0) * 100).toFixed(0)}%</small>
        {item.cluster?.samples.length && !hideImg ? (
          <div className="mini-samples" title="Known crops of this character">
            {item.cluster.samples.slice(0, 4).map((s) => (
              <img key={s.detection_id} src={cropUrl(s.image_id, s.detection_id, 96)} alt="" className={safe.enabled ? "blurred" : ""} />
            ))}
          </div>
        ) : null}
        <div className="button-row wrap">
          <button className="primary" onClick={() => onDecide({ action: "accept" })}>
            ✓ Yes
          </button>
          <button className="secondary" onClick={() => onDecide({ action: "undo" })}>
            No
          </button>
          <button className="secondary" onClick={() => onDecide({ action: "reject" })} title="Not a character">
            ✕
          </button>
          <button className="secondary danger" onClick={onDelete} title="Delete this picture from the NAS">
            Delete
          </button>
        </div>
        <TagInput
          value={name}
          onChange={setName}
          single
          category="character"
          placeholder="actually it is…"
          onSubmit={(v) => v.trim() && onDecide({ action: "accept", name: v.trim() })}
        />
      </div>
    </article>
  );
}

// --------------------------------------------------------------------------- characters

type PruneResult = {
  dry_run: boolean;
  images_checked: number;
  images_affected: number;
  tags_removed: number;
  reasons: {
    no_people: number;
    other_characters_only: number;
    stale_derived: number;
    no_matching_detection: number;
  };
  samples: Array<{ image_id: number; tag_id: number; character: string; source: string; reason: string }>;
};

const PRUNE_REASON_LABEL: Record<string, string> = {
  no_people: "no people detected",
  other_characters_only: "all people confirmed as other characters",
  stale_derived: "stale face match",
  no_matching_detection: "no matching face detection",
};

function PruneMissingModal({ onClose, onOpen }: { onClose: () => void; onOpen: (id: number) => void }) {
  const notice = useNotice();
  const invalidate = useInvalidate();
  const [includeUnassigned, setIncludeUnassigned] = useState(false);
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef, onClose);
  const preview = useQuery({
    queryKey: ["prune-missing-preview", includeUnassigned],
    queryFn: () =>
      post<PruneResult>("/api/characters/prune-missing", {
        dry_run: true,
        include_unassigned: includeUnassigned,
      }),
  });
  const apply = useMutation({
    mutationFn: () =>
      post<PruneResult>("/api/characters/prune-missing", {
        dry_run: false,
        include_unassigned: includeUnassigned,
      }),
    onSuccess: (r) => {
      invalidate();
      notice(`Removed ${r.tags_removed} non-present character tag(s) from ${r.images_affected} image(s).`);
      onClose();
    },
    onError: (e) => notice(e.message),
  });
  const data = preview.data;
  return (
    <div className="modal-backdrop" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <section className="panel-modal" ref={dialogRef} role="dialog" aria-modal="true" aria-label="Check missing characters">
        <button className="modal-close" onClick={onClose} aria-label="Close">
          ×
        </button>
        <h2>Check missing characters</h2>
        <p className="muted">
          Scans detected images for non-manual character tags where the character is not present on the image, and removes them (remembered so WD14 won&apos;t re-apply them). Manually verified tags are never touched.
        </p>
        <label className="muted" style={{ display: "flex", gap: 8, alignItems: "center", margin: "10px 0" }}>
          <input
            type="checkbox"
            checked={includeUnassigned}
            onChange={(e) => setIncludeUnassigned(e.target.checked)}
          />
          Also remove unverified character tags when unassigned people exist on the image
        </label>
        {preview.isLoading && <p className="muted">Checking images…</p>}
        {preview.isError && <p className="error">{preview.error.message}</p>}
        {data && (
          <>
            <p>
              Checked <b>{data.images_checked.toLocaleString()}</b> detected image(s):{" "}
              {data.tags_removed > 0 ? (
                <>
                  found <b>{data.tags_removed.toLocaleString()}</b> character tag(s) to remove across{" "}
                  <b>{data.images_affected.toLocaleString()}</b> image(s).
                </>
              ) : (
                <span className="ok">no non-present character tags found.</span>
              )}
            </p>
            {data.tags_removed > 0 && (
              <p className="muted">
                {Object.entries(data.reasons)
                  .filter(([, count]) => count > 0)
                  .map(([key, count]) => `${PRUNE_REASON_LABEL[key] ?? key}: ${count.toLocaleString()}`)
                  .join(" · ")}
              </p>
            )}
            {data.samples.length > 0 && (
              <div className="list-rows" style={{ maxHeight: 260, overflowY: "auto", margin: "10px 0" }}>
                {data.samples.map((s) => (
                  <div className="list-row" key={`${s.image_id}-${s.tag_id}`}>
                    <button
                      type="button"
                      className="link"
                      onClick={() => {
                        onClose();
                        onOpen(s.image_id);
                      }}
                    >
                      Image #{s.image_id}
                    </button>
                    <b>{pretty(s.character)}</b>
                    <span className="muted">{PRUNE_REASON_LABEL[s.reason] ?? s.reason}</span>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
        <div className="button-row" style={{ marginTop: 14 }}>
          <button
            className="primary"
            disabled={!data || data.tags_removed === 0 || apply.isPending}
            onClick={() => apply.mutate()}
          >
            {apply.isPending
              ? "Removing…"
              : `Remove ${data?.tags_removed.toLocaleString() ?? 0} character tag(s)`}
          </button>
          <button className="secondary" onClick={onClose}>
            Close
          </button>
        </div>
      </section>
    </div>
  );
}

function CharacterList({ onOpen }: { onOpen: (id: number) => void }) {
  const safe = useSafeMode();
  const [q, setQ] = useState("");
  const [pruning, setPruning] = useState(false);
  const debouncedQ = useDebouncedValue(q, 200);
  const PAGE = 120;
  const list = useInfiniteQuery({
    queryKey: ["characters", debouncedQ],
    queryFn: ({ pageParam, signal }) =>
      api<{ total: number; offset: number; items: Character[] }>(
        `/api/characters?limit=${PAGE}&offset=${pageParam}&q=${encodeURIComponent(debouncedQ)}`,
        { signal },
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => {
      const next = (last.offset ?? 0) + last.items.length;
      return next < last.total ? next : undefined;
    },
  });
  const total = list.data?.pages[0]?.total;
  const allCharacters = list.data?.pages.flatMap((p) => p.items) ?? [];
  return (
    <>
      <div className="toolbar">
        <input placeholder="Find a character…" value={q} onChange={(e) => setQ(e.target.value)} />
        <span className="spacer" />
        <button className="secondary" onClick={() => setPruning(true)}>
          Check missing characters…
        </button>
        <span className="count-pill">{total ?? "…"} characters</span>
      </div>
      {pruning && <PruneMissingModal onClose={() => setPruning(false)} onOpen={onOpen} />}
      <div className="character-grid">
        {allCharacters.map((c) => (
          <a
            key={c.id}
            className="character-card"
            href={href("character", String(c.id))}
            title={pretty(c.display_name || c.name)}
            data-testid="character-card"
          >
            <div className={`character-thumbs n${Math.min(4, c.sample_image_ids.length)}`}>
              {c.sample_image_ids.slice(0, 4).map((i) => (
                <img key={i} loading="lazy" src={thumbUrl(i)} alt="" className={safe.enabled ? "blurred" : ""} />
              ))}
            </div>
            <div className="character-label">
              <b>{pretty(c.display_name || c.name)}</b>
              <small className="muted">{c.count.toLocaleString()} images</small>
            </div>
          </a>
        ))}
      </div>
      {list.hasNextPage && (
        <div className="center">
          <button className="secondary" disabled={list.isFetchingNextPage} onClick={() => void list.fetchNextPage()}>
            {list.isFetchingNextPage ? "Loading…" : "Show more characters"}
          </button>
        </div>
      )}
    </>
  );
}

type CharacterDetail = {
  id: number;
  name: string;
  display_name: string | null;
  series: { id: number; name: string } | null;
  aliases: string[];
  image_count: number;
  master_count?: number;
  master_weight?: number;
  suggested: number;
  detections_by_source: Record<string, number>;
  clusters: ClusterItem[];
};

export function CharacterPage({ id, onOpen }: { id: number; onOpen: (id: number) => void }) {
  const notice = useNotice();
  const qc = useQueryClient();
  const [seed, setSeed] = useState(1);
  const [alias, setAlias] = useState("");
  const detail = useQuery({ queryKey: ["character", id], queryFn: () => api<CharacterDetail>(`/api/characters/${id}`) });
  const sample = useQuery({
    queryKey: ["character", id, "spot", seed],
    queryFn: () => api<{ items: Array<{ id: number; image_id: number; source: string; confidence: number }> }>(`/api/characters/${id}/spot-check?n=24&seed=${seed}`),
  });
  const addAlias = useMutation({
    mutationFn: () => post(`/api/characters/${id}/alias?alias=${encodeURIComponent(alias)}`),
    onSuccess: () => {
      setAlias("");
      void qc.invalidateQueries({ queryKey: ["character", id] });
    },
    onError: (e) => notice(e.message),
  });
  const reject = useMutation({
    mutationFn: (detection: number) => post(`/api/detections/${detection}/decision`, { action: "undo" }),
    onSuccess: () => {
      notice("Removed from this character; it goes back to the pool.");
      void qc.invalidateQueries({ queryKey: ["character", id] });
    },
  });
  const d = detail.data;
  if (!d) return <section className="content">{detail.isError ? <p className="error">{detail.error.message}</p> : <p className="muted">Loading…</p>}</section>;
  return (
    <section className="content">
      <a href={href("characters", "named")} className="back">
        ‹ Characters
      </a>
      <div className="section-heading">
        <div>
          <p className="eyebrow">CHARACTER</p>
          <h1>{pretty(d.display_name || d.name)}</h1>
          <p>
            {d.image_count.toLocaleString()} images
            {d.master_count ? ` · ★ ${d.master_count} master (${d.master_weight ?? 5}× weight)` : ""}
            {d.series && (
              <>
                {" "}
                · from{" "}
                <a href="#" onClick={(e) => { e.preventDefault(); searchFor(`series:${d.series!.name}`); }}>
                  {pretty(d.series.name)}
                </a>
              </>
            )}
            {d.suggested ? ` · ${d.suggested} waiting for review` : ""}
          </p>
          <p className="muted">
            Sources: {Object.entries(d.detections_by_source).map(([k, v]) => `${k} ${v}`).join(" · ") || "WD14 tags only"}
          </p>
        </div>
        <button className="primary" onClick={() => searchFor(`character:${d.name}`)}>
          Show all images
        </button>
      </div>
      <div className="toolbar">
        <span className="muted">Aliases:</span>
        {d.aliases.map((a) => (
          <span key={a} className="chip">
            {a}
          </span>
        ))}
        <form onSubmit={(e) => { e.preventDefault(); if (alias.trim()) addAlias.mutate(); }} className="inline-form">
          <input placeholder="add alias (JP/EN name)" value={alias} onChange={(e) => setAlias(e.target.value)} />
        </form>
      </div>
      <CharacterPictures
        id={id}
        name={pretty(d.display_name || d.name)}
        suggestedCount={d.suggested}
        onOpen={onOpen}
      />
      <div className="section-heading small">
        <div>
          <h2>Precision spot-check</h2>
          <p className="muted">A random sample of crops tagged as this character. Click one that is wrong to remove it.</p>
        </div>
        <button className="secondary" onClick={() => setSeed(seed + 1)}>
          New sample
        </button>
      </div>
      <div className="crop-grid">
        {sample.data?.items.map((s) => (
          <div key={s.id} className="crop">
            <img loading="lazy" src={cropUrl(s.image_id, s.id)} alt="" onDoubleClick={() => onOpen(s.image_id)} />
            <span className="crop-meta">{s.source}</span>
            <button className="crop-x" title="Wrong character" onClick={() => reject.mutate(s.id)}>
              ✕
            </button>
          </div>
        ))}
      </div>
      {d.clusters.length > 1 && (
        <>
          <h2>Outfits / styles ({d.clusters.length} clusters)</h2>
          <div className="cluster-list">
            {d.clusters.map((c) => (
              <div className="cluster-card" key={c.id}>
                <span className="eyebrow">CLUSTER {c.id} · {c.size} crops</span>
                <div className="cluster-samples static">
                  {c.samples.map((s) => (
                    <img key={s.detection_id} src={cropUrl(s.image_id, s.detection_id)} alt="" />
                  ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
      <button className="link" onClick={() => navigate("characters", "review")}>
        Review pending suggestions ›
      </button>
    </section>
  );
}

// --------------------------------------------------------------------------- a character's pictures

type VerifiedFilter = "all" | "master" | "verified" | "unverified" | "suggested";
type PictureSort = "newest" | "oldest" | "confidence_desc" | "confidence_asc";
type CharacterPicture = {
  image: ImageItem;
  source: string;
  people: number;
  verified?: boolean;
  is_master?: boolean;
  suggested?: boolean;
  confidence?: number;
};
type PicturePage = { total: number; offset: number; items: CharacterPicture[] };
type MasterResult = {
  updated: number;
  skipped_no_detection: number;
  master_count: number;
  job_id: number | null;
};
const PICTURE_PAGE = 60;
const SOURCE_LABEL: Record<string, string> = {
  wd14: "WD14 tag",
  manual: "added by hand",
  cluster: "face match",
  knn: "face match",
  import: "imported",
};

/** Every picture of a character: open one, review suggestions, set master references, verify, or move / remove. */
function CharacterPictures({
  id,
  name,
  suggestedCount,
  onOpen,
}: {
  id: number;
  name: string;
  suggestedCount: number;
  onOpen: (id: number) => void;
}) {
  const qc = useQueryClient();
  const notice = useNotice();
  const safe = useSafeMode();
  const [verifiedFilter, setVerifiedFilter] = useState<VerifiedFilter>("all");
  const [sort, setSort] = useState<PictureSort>("newest");
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [target, setTarget] = useState("");
  const [deleting, setDeleting] = useState<number[] | null>(null);
  const [focusMove, setFocusMove] = useState(0); // bumping it re-mounts and focuses the input
  const [rerunJobId, setRerunJobId] = useState<number | null>(null);
  const key = ["character", id, "pictures", verifiedFilter, sort] as const;
  const pictures = useInfiniteQuery({
    queryKey: key,
    queryFn: ({ pageParam, signal }) =>
      api<PicturePage>(
        `/api/characters/${id}/images?limit=${PICTURE_PAGE}&offset=${pageParam}&verified=${verifiedFilter}&sort=${sort}`,
        { signal },
      ),
    initialPageParam: 0,
    getNextPageParam: (page) => (page.offset + page.items.length < page.total ? page.offset + page.items.length : undefined),
  });
  const rerunJob = useQuery({
    queryKey: ["character-rerun-job", rerunJobId],
    queryFn: () => api<Job>(`/api/jobs/${rerunJobId!}`),
    enabled: rerunJobId !== null,
    refetchInterval: (query) =>
      query.state.status === "error" || (query.state.data && JOB_FINISHED.includes(query.state.data.status))
        ? false
        : 1500,
  });
  useEffect(() => {
    if (rerunJobId === null || !rerunJob.isError) return;
    setRerunJobId(null);
    notice(rerunJob.error?.message || "Could not check re-run job status.");
  }, [rerunJob.isError, rerunJob.error, rerunJobId, notice]);
  useEffect(() => {
    const done = rerunJob.data;
    if (rerunJobId === null || !done || done.id !== rerunJobId || !JOB_FINISHED.includes(done.status)) return;
    setRerunJobId(null);
    if (done.status !== "done") {
      notice(`Character image re-run did not finish: ${done.error || done.status}`);
      return;
    }
    invalidateAll(qc);
    notice(`Finished re-running pictures for ${name}.`);
  }, [rerunJob.data, rerunJobId, qc, notice, name]);

  const items = pictures.data?.pages.flatMap((p) => p.items) ?? [];
  const total = pictures.data?.pages[0]?.total ?? 0;
  const shown = items.filter((p) => !(safe.enabled && safe.style === "hide" && ratingAbove(p.image.rating, safe.ceiling)));

  const changeFilter = (next: VerifiedFilter) => {
    setVerifiedFilter(next);
    if (next === "suggested" && sort === "newest") setSort("confidence_desc");
    setSelected(new Set());
  };
  const changeSort = (next: PictureSort) => {
    setSort(next);
    setSelected(new Set());
  };

  const move = useMutation({
    mutationFn: ({ ids, to }: { ids: number[]; to: string | null }) =>
      post<{ moved: number; to: { id: number; name: string } | null }>(`/api/characters/${id}/images/move`, {
        image_ids: ids,
        ...(to ? { name: to } : {}),
      }),
    onSuccess: (r, { ids }) => {
      dropPictures(ids);
      setTarget("");
      const what = r.moved === 1 ? "1 picture" : `${r.moved} pictures`;
      notice(r.to ? `Moved ${what} to ${pretty(r.to.name)}.` : `Removed ${what} from ${name}.`);
    },
    onError: (e) => notice(e.message),
  });

  const verify = useMutation({
    mutationFn: (ids: number[]) =>
      post<{ verified: number; job_id?: number | null }>(`/api/characters/${id}/images/verify`, { image_ids: ids }),
    onSuccess: (r, ids) => {
      if (verifiedFilter === "unverified") {
        dropPictures(ids);
      } else {
        const done = new Set(ids);
        qc.setQueryData<InfiniteData<PicturePage>>(key, (data) => {
          if (!data) return data;
          return {
            ...data,
            pages: data.pages.map((p) => ({
              ...p,
              items: p.items.map((item) =>
                done.has(item.image.id) ? { ...item, verified: true, source: "manual", confidence: 1 } : item,
              ),
            })),
          };
        });
        setSelected(new Set());
        void qc.invalidateQueries({ queryKey: ["character", id] });
        void qc.invalidateQueries({ queryKey: ["image"] });
      }
      if (r.job_id) setRerunJobId(r.job_id);
      const what = r.verified === 1 ? "1 picture" : `${r.verified} pictures`;
      notice(`Verified ${what} as ${name}.${r.job_id ? " Searching for suggestions…" : ""}`);
    },
    onError: (e) => notice(e.message),
  });

  const acceptSuggestions = useMutation({
    mutationFn: (ids: number[]) =>
      post<{ accepted: number; job_id?: number | null }>(`/api/characters/${id}/images/suggestions/accept`, {
        image_ids: ids,
      }),
    onSuccess: (r, ids) => {
      dropPictures(ids);
      if (r.job_id) setRerunJobId(r.job_id);
      const what = r.accepted === 1 ? "1 suggestion" : `${r.accepted} suggestions`;
      notice(`Accepted ${what} as ${name}.`);
    },
    onError: (e) => notice(e.message),
  });

  const setMaster = useMutation({
    mutationFn: ({ ids, isMaster }: { ids: number[]; isMaster: boolean }) =>
      post<MasterResult>(`/api/characters/${id}/images/master`, {
        image_ids: ids,
        is_master: isMaster,
        rerun: true,
      }),
    onSuccess: (r, { ids, isMaster }) => {
      if (r.updated > 0) {
        if (
          (isMaster && (verifiedFilter === "unverified" || verifiedFilter === "suggested")) ||
          (!isMaster && verifiedFilter === "master")
        ) {
          dropPictures(ids);
        } else {
          const done = new Set(ids);
          qc.setQueryData<InfiniteData<PicturePage>>(key, (data) => {
            if (!data) return data;
            return {
              ...data,
              pages: data.pages.map((p) => ({
                ...p,
                items: p.items.map((item) =>
                  done.has(item.image.id)
                    ? {
                        ...item,
                        is_master: isMaster,
                        verified: isMaster ? true : item.verified,
                        source: isMaster ? "manual" : item.source,
                        confidence: isMaster ? 1 : item.confidence,
                      }
                    : item,
                ),
              })),
            };
          });
          setSelected(new Set());
          void qc.invalidateQueries({ queryKey: ["character", id] });
          void qc.invalidateQueries({ queryKey: ["image"] });
        }
      }
      if (r.job_id) setRerunJobId(r.job_id);
      const what = r.updated === 1 ? "1 picture" : `${r.updated} pictures`;
      const skippedNote = r.skipped_no_detection
        ? ` (${r.skipped_no_detection} had no face/person crop for ${name})`
        : "";
      const rerunNote = r.job_id ? " Re-running character images…" : "";
      if (r.updated === 0 && r.skipped_no_detection > 0) {
        notice(`No face/person crop found for ${name} on the selected picture(s); draw a box on the image first.`);
      } else {
        notice(
          isMaster
            ? `Marked ${what} as master for ${name}${skippedNote}.${rerunNote}`
            : `Removed master status from ${what}${skippedNote}.${rerunNote}`,
        );
      }
    },
    onError: (e) => notice(e.message),
  });

  const rerun = useMutation({
    mutationFn: () => post<{ job_id: number | null }>(`/api/characters/${id}/recheck`),
    onSuccess: (r) => {
      if (r.job_id) {
        setRerunJobId(r.job_id);
        notice(`Re-running pictures for ${name}…`);
      }
    },
    onError: (e) => notice(e.message),
  });

  /** Take pictures off the grid at once (moved, removed or deleted), then refresh around them. */
  const dropPictures = (ids: number[]) => {
    const gone = new Set(ids);
    qc.setQueryData<InfiniteData<PicturePage>>(key, (data) => {
      if (!data) return data;
      const before = data.pages.reduce((n, p) => n + p.items.length, 0);
      const pages = data.pages.map((p) => ({ ...p, items: p.items.filter((i) => !gone.has(i.image.id)) }));
      const dropped = before - pages.reduce((n, p) => n + p.items.length, 0);
      return { ...data, pages: pages.map((p) => ({ ...p, total: Math.max(0, p.total - dropped) })) };
    });
    setSelected(new Set());
    for (const k of ["character", "characters", "search", "image", "clusters", "cluster", "inbox-stats"])
      void qc.invalidateQueries({ queryKey: [k] });
  };

  const pick = useRangeSelect(shown.map((p) => p.image.id), selected, setSelected);
  const ids = [...selected];
  const unverifiedSelected = shown
    .filter((p) => selected.has(p.image.id) && !(p.verified ?? p.source === "manual"))
    .map((p) => p.image.id);
  const nonMasterSelected = shown
    .filter((p) => selected.has(p.image.id) && !p.is_master)
    .map((p) => p.image.id);
  const masterSelected = shown
    .filter((p) => selected.has(p.image.id) && Boolean(p.is_master))
    .map((p) => p.image.id);
  const moveTo = (to: string) => {
    if (to.trim() && ids.length) move.mutate({ ids, to: to.trim() });
  };
  const rerunState = rerunJob.data?.id === rerunJobId ? rerunJob.data?.status : undefined;
  const rerunLabel =
    rerunJobId === null ? "↻ Re-run images" : rerunState === "running" ? "Re-running…" : "Queued…";

  return (
    <>
      <div className="section-heading small">
        <div>
          <h2>Pictures ({total.toLocaleString()})</h2>
          <p className="muted">
            Click a picture to open it. Mark ★ Master pictures to give them higher weight during recognition — applying master pictures automatically re-runs {name}&apos;s images to check if they still match.
          </p>
        </div>
      </div>
      <div className="toolbar character-pictures-toolbar">
        <div className="segmented" role="group" aria-label="Verification filter">
          <button
            type="button"
            className={verifiedFilter === "all" ? "on" : ""}
            aria-pressed={verifiedFilter === "all"}
            onClick={() => changeFilter("all")}
          >
            All
          </button>
          <button
            type="button"
            className={verifiedFilter === "master" ? "on" : ""}
            aria-pressed={verifiedFilter === "master"}
            onClick={() => changeFilter("master")}
          >
            ★ Master
          </button>
          <button
            type="button"
            className={verifiedFilter === "verified" ? "on" : ""}
            aria-pressed={verifiedFilter === "verified"}
            onClick={() => changeFilter("verified")}
          >
            Verified
          </button>
          <button
            type="button"
            className={verifiedFilter === "unverified" ? "on" : ""}
            aria-pressed={verifiedFilter === "unverified"}
            onClick={() => changeFilter("unverified")}
          >
            Unverified
          </button>
          <button
            type="button"
            className={verifiedFilter === "suggested" ? "on" : ""}
            aria-pressed={verifiedFilter === "suggested"}
            onClick={() => changeFilter("suggested")}
          >
            Suggestions{suggestedCount > 0 ? ` (${suggestedCount.toLocaleString()})` : ""}
          </button>
        </div>
        <span className="spacer" />
        <button
          type="button"
          className="secondary"
          disabled={rerun.isPending || rerunJobId !== null}
          onClick={() => rerun.mutate()}
          title={`Re-evaluate ${name}'s unverified pictures against its current master and confirmed references`}
        >
          {rerunLabel}
        </button>
        <label className="muted sort-control">
          Sort{" "}
          <select
            aria-label="Sort pictures"
            value={sort}
            onChange={(e) => changeSort(e.target.value as PictureSort)}
          >
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
            <option value="confidence_desc">Highest confidence</option>
            <option value="confidence_asc">Lowest confidence</option>
          </select>
        </label>
      </div>
      {!pictures.isLoading && !items.length && (
        <p className="muted">
          {verifiedFilter === "suggested"
            ? `No suggestions for ${name} yet. Verify pictures, mark ★ Master references, or click ↻ Re-run images to search unverified pictures across your library.`
            : verifiedFilter === "master"
              ? `No master pictures set for ${name} yet. Click ★ on clear reference pictures to boost recognition accuracy.`
              : verifiedFilter === "verified"
                ? `No manually verified pictures of ${name} yet.`
                : verifiedFilter === "unverified"
                  ? `Every picture of ${name} has been manually verified.`
                  : `No pictures are tagged as ${name} yet.`}
        </p>
      )}
      <div className="simple-grid character-pictures" onMouseDown={noShiftTextSelect}>
        {shown.map(({ image, source, people, verified, is_master, suggested, confidence }) => {
          const on = selected.has(image.id);
          const isSuggested = Boolean(suggested) || verifiedFilter === "suggested";
          const isMaster = !isSuggested && Boolean(is_master);
          const isVerified = !isSuggested && (verified ?? source === "manual");
          const hidden = safe.enabled && ratingAbove(image.rating, safe.ceiling);
          const hideImg = hidden && safe.style === "hide";
          const confLabel = confidence != null ? ` · ${Math.round(confidence * 100)}%` : "";
          return (
            <div
              className={`art-card char-pic${on ? " selected" : ""}${isMaster ? " is-master" : ""}`}
              key={image.id}
              data-testid="character-picture"
            >
              <button
                className="char-pic-open"
                title={image.path ?? `Image ${image.id}`}
                onClick={(e) => (selected.size || e.ctrlKey || e.metaKey || e.shiftKey ? pick(image.id, e.shiftKey) : onOpen(image.id))}
              >
                {hideImg ? (
                  <span className="blur-cover">{image.rating}</span>
                ) : (
                  <img loading="lazy" src={thumbUrl(image.id)} alt="" className={hidden ? "blurred" : ""} />
                )}
              </button>
              <button
                className={`check${on ? " on" : ""}`}
                role="checkbox"
                aria-checked={on}
                aria-label={`Select picture ${image.id}`}
                onClick={(e) => pick(image.id, e.shiftKey)}
              >
                {on ? "✓" : ""}
              </button>
              <span className="image-meta">
                {isSuggested ? (
                  <span>Suggested{confLabel}</span>
                ) : isMaster ? (
                  <span className="master-tag">★ Master</span>
                ) : isVerified ? (
                  <span className="verified-tag">✓ Verified</span>
                ) : (
                  <span>
                    {SOURCE_LABEL[source] ?? source}
                    {confLabel}
                  </span>
                )}
                <span>{people ? `👤${people}` : ""}</span>
              </span>
              <div className="char-pic-actions">
                <button
                  className={`secondary master${isMaster ? " on" : ""}`}
                  title={
                    isMaster
                      ? `Remove master status from picture ${image.id} and re-run ${name}'s images`
                      : `Set picture ${image.id} as a master reference for ${name} (higher weight) and re-run images`
                  }
                  aria-label={
                    isMaster
                      ? `Remove master status from picture ${image.id}`
                      : `Set picture ${image.id} as master for ${name}`
                  }
                  aria-pressed={isMaster}
                  disabled={setMaster.isPending}
                  onClick={() => setMaster.mutate({ ids: [image.id], isMaster: !isMaster })}
                >
                  ★
                </button>
                {isSuggested ? (
                  <button
                    className="secondary verify"
                    title={`Accept suggestion and tag picture ${image.id} as ${name}`}
                    aria-label={`Accept suggestion ${image.id} as ${name}`}
                    disabled={acceptSuggestions.isPending}
                    onClick={() => acceptSuggestions.mutate([image.id])}
                  >
                    ✓
                  </button>
                ) : (
                  !isVerified && (
                    <button
                      className="secondary verify"
                      title={`Mark ${name} as manually verified on this picture`}
                      aria-label={`Verify picture ${image.id} as ${name}`}
                      disabled={verify.isPending}
                      onClick={() => verify.mutate([image.id])}
                    >
                      ✓
                    </button>
                  )
                )}
                <button
                  className="secondary"
                  onClick={() => {
                    setSelected(new Set([image.id]));
                    setFocusMove((n) => n + 1);
                  }}
                >
                  Move…
                </button>
                <button
                  className="secondary danger"
                  title={`Not ${name}: remove it from this character`}
                  aria-label={`Remove picture ${image.id} from ${name}`}
                  disabled={move.isPending}
                  onClick={() => move.mutate({ ids: [image.id], to: null })}
                >
                  ✕
                </button>
              </div>
            </div>
          );
        })}
      </div>
      {pictures.hasNextPage && (
        <button className="secondary load-more" disabled={pictures.isFetchingNextPage} onClick={() => void pictures.fetchNextPage()}>
          {pictures.isFetchingNextPage ? "Loading…" : `Show more (${(total - items.length).toLocaleString()} left)`}
        </button>
      )}
      {selected.size > 0 && (
        <div className="bulk-bar" role="toolbar" aria-label="Picture actions">
          <b>{selected.size} selected</b>
          <button className="link" onClick={() => setSelected(new Set(shown.map((p) => p.image.id)))}>
            Select all shown
          </button>
          <button className="link" onClick={() => setSelected(new Set())}>
            Clear
          </button>
          {nonMasterSelected.length > 0 && (
            <>
              <span className="sep" />
              <button
                className="primary"
                disabled={setMaster.isPending}
                onClick={() => setMaster.mutate({ ids: nonMasterSelected, isMaster: true })}
              >
                ★ Set master ({nonMasterSelected.length})
              </button>
            </>
          )}
          {masterSelected.length > 0 && (
            <>
              <span className="sep" />
              <button
                className="secondary"
                disabled={setMaster.isPending}
                onClick={() => setMaster.mutate({ ids: masterSelected, isMaster: false })}
              >
                Remove master ({masterSelected.length})
              </button>
            </>
          )}
          {verifiedFilter === "suggested" ? (
            <>
              <span className="sep" />
              <button
                className="primary"
                disabled={acceptSuggestions.isPending}
                onClick={() => acceptSuggestions.mutate(ids)}
              >
                ✓ Accept {ids.length}
              </button>
            </>
          ) : (
            unverifiedSelected.length > 0 && (
              <>
                <span className="sep" />
                <button
                  className="primary"
                  disabled={verify.isPending}
                  onClick={() => verify.mutate(unverifiedSelected)}
                >
                  ✓ Verify {unverifiedSelected.length}
                </button>
              </>
            )
          )}
          <span className="sep" />
          <TagInput
            key={focusMove}
            value={target}
            onChange={setTarget}
            onSubmit={moveTo}
            single
            category="character"
            placeholder="move to character…"
            ariaLabel="Move to character"
            autoFocus={focusMove > 0}
          />
          <button className="primary" disabled={!target.trim() || move.isPending} onClick={() => moveTo(target)}>
            Move {selected.size}
          </button>
          <FindSourcesButton ids={ids} />
          <span className="sep" />
          <button className="secondary danger" disabled={move.isPending} onClick={() => move.mutate({ ids, to: null })}>
            Remove {selected.size} from {name}
          </button>
          <button className="secondary danger" onClick={() => setDeleting(ids)} title="Delete the files from the NAS">
            🗑 Delete {selected.size}…
          </button>
        </div>
      )}
      {deleting && (
        <DeleteDialog
          ids={deleting}
          onCancel={() => setDeleting(null)}
          onDone={() => {
            dropPictures(deleting);
            setDeleting(null);
          }}
        />
      )}
    </>
  );
}

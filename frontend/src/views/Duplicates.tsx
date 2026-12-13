import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { memo, useCallback, useMemo, useRef, useState } from "react";
import { api, formatBytes, post, Rating, ratingAbove, thumbUrl, url } from "../api";
import { useModalFocusTrap } from "../components/Modal";
import { type QueuedDelete, trackDelete, usePendingPaths, workerHint } from "../deleteJobs";
import { useNotice } from "../notice";
import { href } from "../router";
import { useSafeMode } from "../safe";

type Member = {
  id: number;
  width: number;
  height: number;
  size_bytes: number;
  format: string | null;
  rating: string;
  favorite: boolean;
  file_mtime: number;
  tags: number;
  recommended: boolean;
  distance: number | null;
  paths: Array<{ id: number; path: string; size_bytes: number; mtime: number }>;
};
type Group = { group: string; items: Member[] };
type DeleteStatus = { enabled: boolean; allow_delete: boolean; library_writable: boolean; trash_dir: string; reason: string | null };
type Page = { kind: string; total: number; groups: Group[]; delete: DeleteStatus; max_distance?: number };
type TrashItem = {
  path_id: number;
  image_id: number;
  path: string;
  trash_path: string;
  size_bytes: number;
  trashed: string;
  image_still_in_library: boolean;
  rating?: Rating;
};

const PAGE = 15;
const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
const folder = (path: string) => path.split(/[\\/]/).slice(-3, -1).join("/");

function useRefresh() {
  const qc = useQueryClient();
  return () => {
    for (const key of ["duplicates", "trash", "search", "stats", "image"]) void qc.invalidateQueries({ queryKey: [key] });
  };
}

export function Duplicates({ tab, onOpen }: { tab: string; onOpen: (id: number, ids: number[]) => void }) {
  const current = ["similar", "variants", "exact", "trash"].includes(tab) ? tab : "similar";
  const notice = useNotice();
  const regroup = useMutation({
    mutationFn: () => post("/api/duplicates/regroup"),
    onSuccess: () => notice("Regrouping queued; groups refresh when the worker is done."),
  });
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">DUPLICATES</p>
          <h1>Same art, more than once</h1>
          <p>Compare versions side by side and keep the best one. Deleted files go to a trash folder on the NAS and can be restored.</p>
        </div>
        <button className="secondary" onClick={() => regroup.mutate()}>
          Find duplicates again
        </button>
      </div>
      <div className="tabs">
        <a className={current === "similar" ? "active" : ""} href={href("duplicates", "similar")}>Same image</a>
        <a className={current === "variants" ? "active" : ""} href={href("duplicates", "variants")}>Variants</a>
        <a className={current === "exact" ? "active" : ""} href={href("duplicates", "exact")}>Identical files</a>
        <a className={current === "trash" ? "active" : ""} href={href("duplicates", "trash")}>Trash</a>
      </div>
      {current === "trash" ? <Trash onOpen={onOpen} /> : <Groups key={current} kind={current} onOpen={onOpen} />}
    </section>
  );
}

function DisabledBanner({ status }: { status: DeleteStatus }) {
  if (status.enabled) return null;
  return (
    <div className="warning-box">
      <b>Deleting is off.</b> {status.reason} You can still review groups and mark them as not duplicates. See{" "}
      <code>docs/DOCKER_SETUP.md</code> → “Deleting artwork and duplicates”.
    </div>
  );
}

type Choice = { keep: number; remove: Set<number> };

/** Same image: everything but the best version is preselected. Variants: nothing is. */
function defaultChoice(group: Group, kind: string): Choice {
  const keep = group.items.find((m) => m.recommended)?.id ?? group.items[0].id;
  return { keep, remove: kind === "similar" ? new Set(group.items.filter((m) => m.id !== keep).map((m) => m.id)) : new Set() };
}

const allButKeep = (group: Group, keep: number) => new Set(group.items.filter((m) => m.id !== keep).map((m) => m.id));

function Groups({ kind, onOpen }: { kind: string; onOpen: (id: number, ids: number[]) => void }) {
  const notice = useNotice();
  const refresh = useRefresh();
  const pages = useInfiniteQuery({
    queryKey: ["duplicates", kind],
    queryFn: ({ pageParam }) => api<Page>(`/api/duplicates?kind=${kind}&limit=${PAGE}&offset=${pageParam}`),
    initialPageParam: 0,
    getNextPageParam: (last, all) => (all.length * PAGE < last.total ? all.length * PAGE : undefined),
  });
  const first = pages.data?.pages[0];
  const groups = useMemo(() => pages.data?.pages.flatMap((p) => p.groups) ?? [], [pages.data]);
  // Defaults are computed once per loaded page, so a click re-renders only its own group
  // (React.memo below), not every card on the page.
  const defaults = useMemo(() => new Map(groups.map((g) => [g.group, defaultChoice(g, kind)])), [groups, kind]);
  const [choices, setChoices] = useState<Record<string, Choice>>({});
  const [merge, setMerge] = useState(true);
  const [allDialog, setAllDialog] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const choiceOf = (g: Group) => choices[g.group] ?? defaults.get(g.group) ?? defaultChoice(g, kind);
  const setChoice = useCallback((key: string, c: Choice) => setChoices((prev) => ({ ...prev, [key]: c })), []);
  const openRef = useRef(onOpen);
  openRef.current = onOpen;
  const open = useCallback((id: number, ids: number[]) => openRef.current(id, ids), []);
  const selectAll = (on: boolean) =>
    setChoices((prev) => {
      const next = { ...prev };
      for (const g of groups) {
        const keep = (prev[g.group] ?? defaultChoice(g, kind)).keep;
        next[g.group] = { keep, remove: on ? allButKeep(g, keep) : new Set() };
      }
      return next;
    });
  const selected = groups.filter((g) => choiceOf(g).remove.size > 0);
  const versions = selected.reduce((n, g) => n + choiceOf(g).remove.size, 0);
  const enabled = Boolean(first?.delete.enabled);

  const deleteSelected = async () => {
    if (!window.confirm(`Move ${versions} version(s) in ${selected.length} group(s) to the trash on the NAS? They can be restored from the Trash tab.`))
      return;
    // each group becomes a worker job; the answers come back at once (see deleteJobs.tsx)
    let moving = 0;
    let hint = "";
    const problems: string[] = [];
    for (const [i, g] of selected.entries()) {
      setProgress(`Deleting… ${i + 1}/${selected.length}`);
      const c = choiceOf(g);
      try {
        const r = await post<QueuedDelete>("/api/duplicates/resolve", {
          keep: c.keep,
          trash_images: [...c.remove],
          merge_metadata: merge,
        });
        trackDelete(r);
        moving += c.remove.size;
        hint = workerHint(r);
      } catch (e) {
        problems.push((e as Error).message);
      }
    }
    setProgress(null);
    setChoices({});
    notice(
      `Moving ${moving} version(s) to the trash in the background.${hint}${problems.length ? ` Problems: ${problems.slice(0, 3).join("; ")}` : ""}`,
    );
    refresh();
  };

  const bulk = kind !== "exact" && groups.length > 0;
  return (
    <>
      {first && <DisabledBanner status={first.delete} />}
      <div className="toolbar">
        <span className="muted">
          {kind === "similar"
            ? "The same picture saved more than once: re-encoded, resized or converted. Checked pixel by pixel, so the best version is preselected."
            : kind === "variants"
              ? "Same base artwork with a visible difference: edits, expression or outfit changes, censored/uncensored or text versions. Nothing is preselected — use “show differences”."
              : "The exact same file stored in more than one folder. Deleting a copy keeps the artwork and its tags."}
        </span>
        <span className="spacer" />
        <span className="count-pill">{first ? first.total.toLocaleString() : "…"} groups</span>
      </div>
      {bulk && (
        <div className="bulk-dup-bar" data-testid="dup-bulk">
          <button className="secondary" onClick={() => selectAll(true)}>
            Select all
          </button>
          <button className="secondary" disabled={!selected.length} onClick={() => selectAll(false)}>
            Select none
          </button>
          <label className="muted">
            <input type="checkbox" checked={merge} onChange={(e) => setMerge(e.target.checked)} /> copy my tags, favourite and collections
            to the kept versions
          </label>
          <span className="spacer" />
          <button
            className="primary danger-fill"
            disabled={!enabled || !versions || progress !== null}
            title={enabled ? "Moves the files to the trash folder on the NAS" : first?.delete.reason ?? ""}
            onClick={() => void deleteSelected()}
          >
            {progress ?? `Delete selected (${versions} in ${selected.length} group${selected.length === 1 ? "" : "s"})`}
          </button>
          <button className="secondary danger" disabled={!enabled} onClick={() => setAllDialog(true)}>
            Delete in all {first?.total.toLocaleString()} group{first?.total === 1 ? "" : "s"}…
          </button>
        </div>
      )}
      {pages.isError && <p className="error">{pages.error.message}</p>}
      {!pages.isLoading && !groups.length && (
        <div className="empty">
          <span>✓</span>
          <h2>No duplicates</h2>
          <p>{kind === "similar" ? "Grouping runs after each scan; use “Find duplicates again” after changing the threshold." : "No file is stored twice."}</p>
        </div>
      )}
      <div className="dup-list">
        {groups.map((g) =>
          kind === "exact" ? (
            <ExactGroup key={g.group} group={g} status={first!.delete} onOpen={onOpen} />
          ) : (
            <SimilarGroup
              key={g.group}
              group={g}
              status={first!.delete}
              onOpen={open}
              choice={choiceOf(g)}
              onChoose={setChoice}
              merge={merge}
            />
          ),
        )}
      </div>
      {pages.hasNextPage && (
        <button className="secondary load-more" disabled={pages.isFetchingNextPage} onClick={() => void pages.fetchNextPage()}>
          Load more groups
        </button>
      )}
      {allDialog && <DeleteAllDialog kind={kind} merge={merge} onClose={() => setAllDialog(false)} />}
    </>
  );
}

/** "Delete in all groups": a background job keeps the recommended version of every group. */
function DeleteAllDialog({ kind, merge, onClose }: { kind: string; merge: boolean; onClose: () => void }) {
  const notice = useNotice();
  const summary = useQuery({
    queryKey: ["duplicates-summary", kind],
    queryFn: () => api<{ groups: number; versions: number }>(`/api/duplicates/summary?kind=${kind}`),
  });
  const run = useMutation({
    mutationFn: () => post<{ queued: boolean; groups: number; versions: number }>("/api/duplicates/resolve-all", { kind, merge_metadata: merge, confirm: true }),
    onSuccess: (r) => {
      notice(
        r.queued
          ? `Working through ${r.groups.toLocaleString()} groups in the background; progress is on the Processing page.`
          : "That job is already queued.",
      );
      onClose();
    },
    onError: (e) => notice(e.message),
  });
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef, onClose);
  const s = summary.data;
  return (
    <div className="modal-backdrop delete-backdrop" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <section className="delete-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-label="Delete in all groups">
        <h2>Delete in all {s ? s.groups.toLocaleString() : "…"} groups?</h2>
        <p>
          In every {kind === "similar" ? "same-image" : "variant"} group the <b>recommended version is kept</b> (most pixels, then a lossless
          format, then the bigger file) and the other <b>{s ? s.versions.toLocaleString() : "…"} versions</b> move to the trash folder on the
          NAS. That includes groups you have not loaded or looked at.
        </p>
        {kind === "variants" && (
          <p className="warning-box">
            Variants are <b>different pictures</b> (edits, censored/uncensored, text versions): only one of each set is kept.
          </p>
        )}
        <p className="muted">
          Everything can be restored from Duplicates → Trash until you empty it.{merge ? " Your tags, favourite and collections are copied to the kept versions." : ""}
        </p>
        <div className="button-row">
          <button className="primary danger-fill" disabled={!s || !s.versions || run.isPending} onClick={() => run.mutate()}>
            Move {s ? s.versions.toLocaleString() : "…"} versions to trash
          </button>
          <button className="secondary" onClick={onClose} autoFocus>
            Cancel
          </button>
        </div>
      </section>
    </div>
  );
}

function MemberCard({ m, best, children, onOpen, diffAgainst }: { m: Member; best?: Member; children?: React.ReactNode; onOpen: () => void; diffAgainst?: number }) {
  const safe = useSafeMode();
  const [showDiff, setShowDiff] = useState(false);
  const hidden = safe.enabled && ratingAbove(m.rating as Rating, safe.ceiling);
  const hideImg = hidden && safe.style === "hide";
  const diff = (a: number, b: number, unit = "") => (b && a !== b ? ` (${a > b ? "+" : ""}${Math.round(((a - b) / b) * 100)}%${unit})` : "");
  return (
    <div className={`dup-card${m.recommended ? " best" : ""}`}>
      <button className="dup-thumb" onClick={onOpen} title="Open">
        {hideImg ? (
          <span className="blur-cover">{m.rating}</span>
        ) : (
          <img
            loading="lazy"
            src={showDiff && diffAgainst !== undefined ? url(`/api/duplicates/diff?a=${diffAgainst}&b=${m.id}`) : thumbUrl(m.id)}
            alt=""
            className={hidden ? "blurred" : ""}
          />
        )}
        {hidden && !hideImg && <span className="blur-cover">{m.rating}</span>}
        {m.recommended && <span className="badge">recommended</span>}
        {showDiff && <span className="badge diff">differences in red</span>}
      </button>
      {diffAgainst !== undefined && diffAgainst !== m.id && (
        <button className="link diff-toggle" onClick={() => setShowDiff(!showDiff)}>
          {showDiff ? "show picture" : "show differences"}
        </button>
      )}
      <div className="dup-meta">
        <b>
          {m.width}×{m.height}
          {best && best.id !== m.id ? <span className="muted">{diff(m.width * m.height, best.width * best.height, " px")}</span> : null}
        </b>
        <span>
          {formatBytes(m.size_bytes)} · {(m.format ?? "?").toUpperCase()}
          {m.distance ? ` · ${m.distance} bit${m.distance > 1 ? "s" : ""} apart` : m.distance === 0 && !m.recommended ? " · visually identical" : ""}
        </span>
        <span className="muted">
          {m.tags} tags{m.favorite ? " · ★" : ""} · {new Date(m.file_mtime * 1000).toLocaleDateString()}
        </span>
        {m.paths.map((p) => (
          <span key={p.id} className="dup-path" title={p.path}>
            {folder(p.path)}/<b>{fileName(p.path)}</b>
          </span>
        ))}
        {children}
      </div>
    </div>
  );
}

const SimilarGroup = memo(function SimilarGroup({
  group,
  status,
  onOpen,
  choice,
  onChoose,
  merge,
}: {
  group: Group;
  status: DeleteStatus;
  onOpen: (id: number, ids: number[]) => void;
  choice: Choice;
  onChoose: (group: string, choice: Choice) => void;
  merge: boolean;
}) {
  const onChange = (c: Choice) => onChoose(group.group, c);
  const notice = useNotice();
  const refresh = useRefresh();
  const { keep, remove } = choice;
  const [expanded, setExpanded] = useState(false);
  const shown = expanded ? group.items : group.items.slice(0, 12);
  const ids = group.items.map((m) => m.id);
  const best = group.items.find((m) => m.id === keep);
  const everything = remove.size === group.items.length - 1;
  const setKeep = (id: number) => {
    const next = new Set(remove);
    next.delete(id);
    onChange({ keep: id, remove: next });
  };
  const toggle = (id: number, on: boolean) => {
    const next = new Set(remove);
    if (on) next.add(id);
    else next.delete(id);
    onChange({ keep, remove: next });
  };
  const resolve = useMutation({
    mutationFn: async () => {
      const moving = remove.size;
      const r = await post<QueuedDelete>("/api/duplicates/resolve", { keep, trash_images: [...remove], merge_metadata: merge });
      return { r, moving };
    },
    onSuccess: ({ r, moving }) => {
      trackDelete(r);
      notice(`Moving ${moving} version(s) to the trash in the background.${workerHint(r)}`);
      refresh(); // the server already hid them: the group leaves the list
    },
    onError: (e) => notice(e.message),
  });
  const keepAll = useMutation({
    mutationFn: () => post("/api/duplicates/keep-all", { image_ids: ids }),
    onSuccess: () => {
      notice("Kept all versions; this group will not come back.");
      refresh();
    },
  });
  return (
    <article className="dup-group" data-testid="dup-group">
      <div className="dup-row">
        {shown.map((m) => (
          <MemberCard key={m.id} m={m} best={best} onOpen={() => onOpen(m.id, ids)} diffAgainst={keep}>
            <div className="dup-choice">
              <label>
                <input type="radio" name={`keep-${group.group}`} checked={keep === m.id} onChange={() => setKeep(m.id)} /> keep
              </label>
              {keep !== m.id && (
                <label className={remove.has(m.id) ? "danger" : ""}>
                  <input type="checkbox" checked={remove.has(m.id)} onChange={(e) => toggle(m.id, e.target.checked)} /> delete
                </label>
              )}
            </div>
          </MemberCard>
        ))}
      </div>
      {group.items.length > shown.length && (
        <button className="link" onClick={() => setExpanded(true)}>
          show all {group.items.length} versions
        </button>
      )}
      <div className="dup-actions">
        <button
          className="link"
          onClick={() => onChange({ keep, remove: everything ? new Set() : allButKeep(group, keep) })}
        >
          {everything ? "select none" : "select all but the kept one"}
        </button>
        <span className="spacer" />
        <button className="secondary" disabled={keepAll.isPending} onClick={() => keepAll.mutate()}>
          Not duplicates
        </button>
        <button
          className="primary danger-fill"
          disabled={!status.enabled || !remove.size || resolve.isPending}
          title={status.enabled ? "Moves the files to the trash folder on the NAS" : status.reason ?? ""}
          onClick={() => resolve.mutate()}
        >
          Delete {remove.size} version{remove.size === 1 ? "" : "s"}
        </button>
      </div>
    </article>
  );
});

function ExactGroup({ group, status, onOpen }: { group: Group; status: DeleteStatus; onOpen: (id: number, ids: number[]) => void }) {
  const notice = useNotice();
  const m = group.items[0];
  const pending = usePendingPaths();
  const drop = useMutation({
    mutationFn: async (pathIds: number[]) => ({ pathIds, r: await post<QueuedDelete>("/api/duplicates/resolve", { trash_paths: pathIds }) }),
    onSuccess: ({ pathIds, r }) => {
      trackDelete(r, pathIds); // the rows say "deleting…" until the worker is done
      notice(`Moving ${pathIds.length} copy(ies) to the trash in the background.${workerHint(r)}`);
    },
    onError: (e) => notice(e.message),
  });
  const busy = drop.isPending || m.paths.some((p) => pending.has(p.id));
  return (
    <article className="dup-group exact" data-testid="dup-group">
      <MemberCard m={m} onOpen={() => onOpen(m.id, [m.id])}>
        <div className="exact-paths">
          {m.paths.map((p, index) => (
            <div key={p.id} className="list-row">
              <code title={p.path}>{p.path}</code>
              {index === 0 ? (
                <span className="muted">kept</span>
              ) : pending.has(p.id) ? (
                <span className="muted">deleting…</span>
              ) : (
                <button className="link danger" disabled={!status.enabled || drop.isPending} onClick={() => drop.mutate([p.id])}>
                  delete this copy
                </button>
              )}
            </div>
          ))}
          {m.paths.length > 2 && (
            <button className="secondary" disabled={!status.enabled || busy} onClick={() => drop.mutate(m.paths.slice(1).map((p) => p.id))}>
              Keep only the first
            </button>
          )}
        </div>
      </MemberCard>
    </article>
  );
}

function Trash({ onOpen }: { onOpen: (id: number, ids: number[]) => void }) {
  const notice = useNotice();
  const safe = useSafeMode();
  const refresh = useRefresh();
  const PAGE = 100;
  const trash = useInfiniteQuery({
    queryKey: ["trash"],
    queryFn: ({ pageParam }) =>
      api<{ total: number; total_bytes?: number; offset?: number; delete: DeleteStatus; items: TrashItem[] }>(
        `/api/trash?limit=${PAGE}&offset=${pageParam}`,
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => {
      const next = (last.offset ?? 0) + last.items.length;
      return next < last.total ? next : undefined;
    },
  });
  const firstPage = trash.data?.pages[0];
  const items = trash.data?.pages.flatMap((p) => p.items) ?? [];
  const restore = useMutation({
    mutationFn: (imageId: number) => post<{ restored: number }>(`/api/trash/${imageId}/restore`),
    onSuccess: (r) => {
      notice(`Restored ${r.restored} file(s).`);
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  const empty = useMutation({
    mutationFn: () => post<{ deleted_files: number; removed_images: number; errors: string[] }>("/api/trash/empty", { confirm: true }),
    onSuccess: (r) => {
      notice(`Permanently deleted ${r.deleted_files} file(s).${r.errors.length ? ` Problems: ${r.errors.join("; ")}` : ""}`);
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  const bytes = firstPage?.total_bytes ?? items.reduce((sum, i) => sum + (i.size_bytes || 0), 0);
  return (
    <>
      {firstPage && <DisabledBanner status={firstPage.delete} />}
      <div className="toolbar">
        <span className="muted">
          Files live in <code>{firstPage?.delete.trash_dir ?? ".artwork-board-trash"}</code> at the top of the library share until you empty the trash.
        </span>
        <span className="spacer" />
        <span className="count-pill">
          {firstPage?.total ?? "…"} files · {formatBytes(bytes)}
        </span>
        <button
          className="primary danger-fill"
          disabled={!items.length || !firstPage?.delete.enabled || empty.isPending}
          onClick={() => {
            if (window.confirm(`Permanently delete ${firstPage?.total} file(s) from the NAS? This cannot be undone.`)) empty.mutate();
          }}
        >
          Empty trash
        </button>
      </div>
      {!trash.isLoading && !items.length && (
        <div className="empty">
          <span>🗑</span>
          <h2>Trash is empty</h2>
        </div>
      )}
      <div className="trash-list">
        {items.map((item) => {
          const hidden = safe.enabled && (!item.rating || ratingAbove(item.rating, safe.ceiling));
          const hideImg = hidden && safe.style === "hide";
          return (
            <div key={item.path_id} className="trash-row">
              <button className="dup-thumb small" onClick={() => onOpen(item.image_id, [item.image_id])}>
                {hideImg ? (
                  <span className="blur-cover">{item.rating ?? "hidden"}</span>
                ) : (
                  <img loading="lazy" src={thumbUrl(item.image_id)} alt="" className={hidden ? "blurred" : ""} />
                )}
              </button>
              <div className="trash-info">
                <b>{fileName(item.path)}</b>
                <span className="muted" title={item.path}>
                  from {item.path} · {formatBytes(item.size_bytes)}
                  {item.image_still_in_library ? " · another copy is still in the library" : ""}
                </span>
              </div>
              <button className="secondary" disabled={!firstPage?.delete.enabled || restore.isPending} onClick={() => restore.mutate(item.image_id)}>
                Restore
              </button>
            </div>
          );
        })}
      </div>
      {trash.hasNextPage && (
        <div className="center">
          <button className="secondary" disabled={trash.isFetchingNextPage} onClick={() => void trash.fetchNextPage()}>
            {trash.isFetchingNextPage ? "Loading…" : "Show more"}
          </button>
        </div>
      )}
    </>
  );
}

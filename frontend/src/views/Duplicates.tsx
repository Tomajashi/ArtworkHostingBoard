import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, formatBytes, post, thumbUrl } from "../api";
import { useNotice } from "../notice";
import { href } from "../router";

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
type TrashItem = { path_id: number; image_id: number; path: string; trash_path: string; size_bytes: number; trashed: string; image_still_in_library: boolean };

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
      {current === "trash" ? <Trash onOpen={onOpen} /> : <Groups kind={current} onOpen={onOpen} />}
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

function Groups({ kind, onOpen }: { kind: string; onOpen: (id: number, ids: number[]) => void }) {
  const pages = useInfiniteQuery({
    queryKey: ["duplicates", kind],
    queryFn: ({ pageParam }) => api<Page>(`/api/duplicates?kind=${kind}&limit=${PAGE}&offset=${pageParam}`),
    initialPageParam: 0,
    getNextPageParam: (last, all) => (all.length * PAGE < last.total ? all.length * PAGE : undefined),
  });
  const first = pages.data?.pages[0];
  const groups = pages.data?.pages.flatMap((p) => p.groups) ?? [];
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
            <SimilarGroup key={g.group} group={g} status={first!.delete} onOpen={onOpen} variants={kind === "variants"} />
          ),
        )}
      </div>
      {pages.hasNextPage && (
        <button className="secondary load-more" disabled={pages.isFetchingNextPage} onClick={() => void pages.fetchNextPage()}>
          Load more groups
        </button>
      )}
    </>
  );
}

function MemberCard({ m, best, children, onOpen, diffAgainst }: { m: Member; best?: Member; children?: React.ReactNode; onOpen: () => void; diffAgainst?: number }) {
  const [showDiff, setShowDiff] = useState(false);
  const diff = (a: number, b: number, unit = "") => (b && a !== b ? ` (${a > b ? "+" : ""}${Math.round(((a - b) / b) * 100)}%${unit})` : "");
  return (
    <div className={`dup-card${m.recommended ? " best" : ""}`}>
      <button className="dup-thumb" onClick={onOpen} title="Open">
        <img
          loading="lazy"
          src={showDiff && diffAgainst !== undefined ? `/api/duplicates/diff?a=${diffAgainst}&b=${m.id}` : thumbUrl(m.id)}
          alt=""
        />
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

function SimilarGroup({ group, status, onOpen, variants = false }: { group: Group; status: DeleteStatus; onOpen: (id: number, ids: number[]) => void; variants?: boolean }) {
  const notice = useNotice();
  const refresh = useRefresh();
  const initialKeep = group.items.find((m) => m.recommended)?.id ?? group.items[0].id;
  const [keep, setKeep] = useState(initialKeep);
  // variants are different pictures: never preselect them for deletion
  const [remove, setRemove] = useState<Set<number>>(() =>
    variants ? new Set() : new Set(group.items.filter((m) => m.id !== initialKeep).map((m) => m.id)),
  );
  const [expanded, setExpanded] = useState(false);
  const shown = expanded ? group.items : group.items.slice(0, 12);
  const [merge, setMerge] = useState(true);
  useEffect(() => {
    setRemove((prev) => {
      const next = new Set(prev);
      next.delete(keep);
      return next;
    });
  }, [keep]);
  const ids = group.items.map((m) => m.id);
  const best = group.items.find((m) => m.id === keep);
  const resolve = useMutation({
    mutationFn: () => post<{ trashed_images: number; merged_tags: number; errors: string[] }>("/api/duplicates/resolve", { keep, trash_images: [...remove], merge_metadata: merge }),
    onSuccess: (r) => {
      notice(
        r.errors.length
          ? `Problems: ${r.errors.join("; ")}`
          : `Moved ${r.trashed_images} version(s) to the trash${r.merged_tags ? `, copied ${r.merged_tags} tag(s) to the kept one` : ""}.`,
      );
      refresh();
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
                  <input
                    type="checkbox"
                    checked={remove.has(m.id)}
                    onChange={(e) =>
                      setRemove((prev) => {
                        const next = new Set(prev);
                        if (e.target.checked) next.add(m.id);
                        else next.delete(m.id);
                        return next;
                      })
                    }
                  />{" "}
                  delete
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
        <label className="muted">
          <input type="checkbox" checked={merge} onChange={(e) => setMerge(e.target.checked)} /> copy my tags, favourite and collections to the kept version
        </label>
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
}

function ExactGroup({ group, status, onOpen }: { group: Group; status: DeleteStatus; onOpen: (id: number, ids: number[]) => void }) {
  const notice = useNotice();
  const refresh = useRefresh();
  const m = group.items[0];
  const drop = useMutation({
    mutationFn: (pathIds: number[]) => post<{ trashed_paths: number; errors: string[] }>("/api/duplicates/resolve", { trash_paths: pathIds }),
    onSuccess: (r) => {
      notice(r.errors.length ? r.errors.join("; ") : `Moved ${r.trashed_paths} copy(ies) to the trash.`);
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  return (
    <article className="dup-group exact" data-testid="dup-group">
      <MemberCard m={m} onOpen={() => onOpen(m.id, [m.id])}>
        <div className="exact-paths">
          {m.paths.map((p, index) => (
            <div key={p.id} className="list-row">
              <code title={p.path}>{p.path}</code>
              {index === 0 ? (
                <span className="muted">kept</span>
              ) : (
                <button className="link danger" disabled={!status.enabled || drop.isPending} onClick={() => drop.mutate([p.id])}>
                  delete this copy
                </button>
              )}
            </div>
          ))}
          {m.paths.length > 2 && (
            <button className="secondary" disabled={!status.enabled} onClick={() => drop.mutate(m.paths.slice(1).map((p) => p.id))}>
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
  const refresh = useRefresh();
  const trash = useQuery({ queryKey: ["trash"], queryFn: () => api<{ total: number; delete: DeleteStatus; items: TrashItem[] }>("/api/trash?limit=200") });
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
  const items = trash.data?.items ?? [];
  const bytes = items.reduce((sum, i) => sum + (i.size_bytes || 0), 0);
  return (
    <>
      {trash.data && <DisabledBanner status={trash.data.delete} />}
      <div className="toolbar">
        <span className="muted">
          Files live in <code>{trash.data?.delete.trash_dir ?? ".artwork-board-trash"}</code> at the top of the library share until you empty the trash.
        </span>
        <span className="spacer" />
        <span className="count-pill">
          {trash.data?.total ?? "…"} files · {formatBytes(bytes)}
        </span>
        <button
          className="primary danger-fill"
          disabled={!items.length || !trash.data?.delete.enabled || empty.isPending}
          onClick={() => {
            if (window.confirm(`Permanently delete ${trash.data?.total} file(s) from the NAS? This cannot be undone.`)) empty.mutate();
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
        {items.map((item) => (
          <div key={item.path_id} className="trash-row">
            <button className="dup-thumb small" onClick={() => onOpen(item.image_id, [item.image_id])}>
              <img loading="lazy" src={thumbUrl(item.image_id)} alt="" />
            </button>
            <div className="trash-info">
              <b>{fileName(item.path)}</b>
              <span className="muted" title={item.path}>
                from {item.path} · {formatBytes(item.size_bytes)}
                {item.image_still_in_library ? " · another copy is still in the library" : ""}
              </span>
            </div>
            <button className="secondary" disabled={!trash.data?.delete.enabled || restore.isPending} onClick={() => restore.mutate(item.image_id)}>
              Restore
            </button>
          </div>
        ))}
      </div>
    </>
  );
}

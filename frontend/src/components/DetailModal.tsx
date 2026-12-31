import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, RefObject, useEffect, useRef, useState } from "react";
import {
  api,
  copyText,
  cropUrl,
  del,
  DetectionItem,
  fileUrl,
  formatBytes,
  formatDuration,
  ImageDetail,
  patch,
  post,
  pretty,
  previewUrl,
  ratingAbove,
  thumbUrl,
} from "../api";
import { useNotice } from "../notice";
import { href } from "../router";
import { useSafeMode } from "../safe";
import { DeleteDialog } from "./DeleteDialog";
import { useModalFocusTrap } from "./Modal";
import { SourcesPanel, useSauceReady } from "./SauceNao";
import { TagInput } from "./TagInput";

type Box = { x: number; y: number; w: number; h: number };
const MIN_BOX = 0.02;
const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"] as const;
type Handle = (typeof HANDLES)[number];
type DragKind = "move" | Handle;

const clamp01 = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const round4 = (v: number) => Math.round(v * 10_000) / 10_000;

function applyBoxDrag(startBox: Box, kind: DragKind, dx: number, dy: number): Box {
  if (kind === "move") {
    return {
      x: clamp01(startBox.x + dx, 0, 1 - startBox.w),
      y: clamp01(startBox.y + dy, 0, 1 - startBox.h),
      w: startBox.w,
      h: startBox.h,
    };
  }
  let left = startBox.x;
  let right = startBox.x + startBox.w;
  let top = startBox.y;
  let bottom = startBox.y + startBox.h;
  if (kind.includes("w")) left = clamp01(startBox.x + dx, 0, right - MIN_BOX);
  if (kind.includes("e")) right = clamp01(startBox.x + startBox.w + dx, left + MIN_BOX, 1);
  if (kind.includes("n")) top = clamp01(startBox.y + dy, 0, bottom - MIN_BOX);
  if (kind.includes("s")) bottom = clamp01(startBox.y + startBox.h + dy, top + MIN_BOX, 1);
  return { x: left, y: top, w: right - left, h: bottom - top };
}

const CATEGORY_ORDER = ["character", "series", "artist", "general", "meta", "custom"];

export function DetailModal({
  id,
  ids,
  onClose,
  onNavigate,
  onDeleted,
  findSource = false,
}: {
  id: number;
  ids: number[];
  onClose: () => void;
  onNavigate: (id: number) => void;
  /** The artwork was deleted: show the next one or close. */
  onDeleted: (id: number) => void;
  /** Opened from a grid card's 🔎: start the SauceNAO search right away. */
  findSource?: boolean;
}) {
  const qc = useQueryClient();
  const notice = useNotice();
  const safe = useSafeMode();
  const sauceReady = useSauceReady();
  // bumped by "Find source" (here or on a grid card): the Source section scrolls in and searches
  const [findSourceAsk, setFindSourceAsk] = useState(findSource ? 1 : 0);
  const [exif, setExif] = useState(false);
  const [drawMode, setDrawMode] = useState(false);
  const [drawing, setDrawing] = useState(false);
  const [draft, setDraft] = useState<Box | null>(null);
  const [activeBox, setActiveBox] = useState<number | null>(null);
  const [editingBox, setEditingBox] = useState<{ id: number; box: Box } | null>(null);
  const [newTag, setNewTag] = useState("");
  const [newCategory, setNewCategory] = useState("general");
  const [reveal, setReveal] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [unplayable, setUnplayable] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLVideoElement>(null);
  const start = useRef<{ x: number; y: number } | null>(null);
  const boxDrag = useRef<{
    target: number | "draft";
    kind: DragKind;
    startPt: { x: number; y: number };
    startClient: { x: number; y: number };
    startBox: Box;
    latest: Box;
    moved: boolean;
  } | null>(null);
  const suppressClick = useRef(false);
  const wrap = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef);
  const leaveTo = useBackCloses(onClose);
  /** In-viewer links to other pages: close, and let Back return to the page under the viewer. */
  const followOut = (event: ReactMouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    leaveTo(event.currentTarget.hash);
  };

  const detail = useQuery({
    queryKey: ["image", id, exif],
    queryFn: () => api<ImageDetail>(`/api/images/${id}?exif=${exif}`),
  });
  const refresh = () => {
    void qc.invalidateQueries({ queryKey: ["image", id] });
    void qc.invalidateQueries({ queryKey: ["search"] });
    void qc.invalidateQueries({ queryKey: ["clusters"] });
    void qc.invalidateQueries({ queryKey: ["inbox"] });
  };
  const run = useMutation({
    mutationFn: (fn: () => Promise<unknown>) => fn(),
    onSuccess: refresh,
    onError: (e) => notice(e.message),
  });

  const index = ids.indexOf(id);
  const mountedId = useRef(id);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (["INPUT", "SELECT", "TEXTAREA", "VIDEO"].includes((event.target as HTMLElement)?.tagName)) return;  // arrows seek a video
      if (event.key === "Escape") onClose();
      if (event.key === "Delete") setDeleting(true);
      if (event.key === "ArrowRight" && index >= 0 && index < ids.length - 1) onNavigate(ids[index + 1]);
      if (event.key === "ArrowLeft" && index > 0) onNavigate(ids[index - 1]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onNavigate, ids, index]);
  useEffect(() => {
    if (mountedId.current !== id) {
      mountedId.current = id;
      setFindSourceAsk(0);
    }
    setExif(false);
    setActiveBox(null);
    setEditingBox(null);
    setDrawing(false);
    setDraft(null);
    setReveal(false);
    setDeleting(false);
    setUnplayable(false);
  }, [id]);

  const clientPoint = (clientX: number, clientY: number) => {
    const rect = frame.current!.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (clientY - rect.top) / rect.height)),
    };
  };
  const point = (event: ReactPointerEvent) => clientPoint(event.clientX, event.clientY);
  const onDown = (event: ReactPointerEvent) => {
    if (!drawMode || boxDrag.current) return;
    if ((event.target as Element).closest(".bbox.draft, .bbox-handle")) return;
    event.preventDefault();
    (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
    start.current = point(event);
    setDrawing(true);
    setDraft({ ...start.current, w: 0, h: 0 });
  };
  const onMove = (event: ReactPointerEvent) => {
    if (!drawMode || !start.current) return;
    const p = point(event);
    setDraft({
      x: Math.min(p.x, start.current.x),
      y: Math.min(p.y, start.current.y),
      w: Math.abs(p.x - start.current.x),
      h: Math.abs(p.y - start.current.y),
    });
  };
  const onUp = () => {
    if (!start.current) return;
    start.current = null;
    setDrawing(false);
    setDraft((curr) => (curr && curr.w >= MIN_BOX && curr.h >= MIN_BOX ? curr : null));
  };

  const startBoxDrag = (event: ReactPointerEvent, target: number | "draft", kind: DragKind, startBox: Box) => {
    if (event.button !== 0 && event.pointerType === "mouse") return;
    event.stopPropagation();
    event.preventDefault();
    if (!frame.current) return;
    const startPt = clientPoint(event.clientX, event.clientY);
    boxDrag.current = {
      target,
      kind,
      startPt,
      startClient: { x: event.clientX, y: event.clientY },
      startBox,
      latest: startBox,
      moved: false,
    };

    const handleMove = (ev: PointerEvent) => {
      const drag = boxDrag.current;
      if (!drag || !frame.current) return;
      if (!drag.moved && Math.hypot(ev.clientX - drag.startClient.x, ev.clientY - drag.startClient.y) < 3) return;
      drag.moved = true;
      const pt = clientPoint(ev.clientX, ev.clientY);
      const next = applyBoxDrag(drag.startBox, drag.kind, pt.x - drag.startPt.x, pt.y - drag.startPt.y);
      drag.latest = next;
      if (drag.target === "draft") setDraft(next);
      else setEditingBox({ id: drag.target, box: next });
    };

    const handleUp = () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
      const drag = boxDrag.current;
      boxDrag.current = null;
      if (!drag || !drag.moved) return;
      suppressClick.current = true;
      window.setTimeout(() => {
        suppressClick.current = false;
      }, 0);
      if (drag.target !== "draft") {
        const detectionId = drag.target;
        const payload = {
          x: round4(drag.latest.x),
          y: round4(drag.latest.y),
          w: round4(drag.latest.w),
          h: round4(drag.latest.h),
        };
        run.mutate(async () => {
          await patch(`/api/detections/${detectionId}`, payload);
          setEditingBox((curr) => (curr?.id === detectionId ? null : curr));
          notice("Box updated.");
        });
      }
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
  };

  const data = detail.data;
  const blurred = !reveal && data && safe.enabled && ratingAbove(data.rating, safe.ceiling);
  const artists = data?.tags.artist ?? [];
  const activeDetection = data?.detections.find((d) => d.id === activeBox) ?? null;
  const isVideo = data?.media_kind === "video";
  const zoomed = useTouchViewer({
    wrap,
    frame,
    enabled: Boolean(data) && !isVideo && !drawMode,
    resetKey: id,
    onSwipe: (step) => {
      const next = index >= 0 ? ids[index + step] : undefined;
      if (next === undefined) return false;
      onNavigate(next);
      return true;
    },
  });
  const seek = (ms: number | null | undefined) => {
    const v = player.current;
    if (!v) return;
    v.currentTime = (ms ?? 0) / 1000;
    v.pause();
  };

  return (
    <div
      className="modal-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section className="detail-modal" ref={dialogRef} role="dialog" aria-modal="true" aria-label={`Image ${id}`}>
        <button className="modal-close" onClick={onClose} aria-label="Close">
          ×
        </button>
        {detail.isLoading && <div className="center">Loading image…</div>}
        {detail.isError && <p className="error">{detail.error.message}</p>}
        {data && (
          <>
            <div className={`detail-image-wrap${isVideo ? " video" : " touch-viewer"}${zoomed ? " zoomed" : ""}`} ref={wrap}>
              {index > 0 && (
                <button className="nav-arrow left" onClick={() => onNavigate(ids[index - 1])} aria-label="Previous">
                  ‹
                </button>
              )}
              {isVideo ? (
                <div className="video-frame">
                  {blurred ? (
                    <button type="button" className="blur-cover big" onClick={() => setReveal(true)}>
                      {data.rating} · click to reveal
                    </button>
                  ) : unplayable ? (
                    <div className="video-unplayable">
                      <img className="detail-image" src={previewUrl(id)} alt={`Video ${id}`} />
                      <p>
                        This browser cannot play this video&apos;s format ({data.format}).{" "}
                        <a href={fileUrl(id, true)}>Download it</a> or open it on your PC.
                      </p>
                    </div>
                  ) : (
                    <video
                      ref={player}
                      className="detail-video"
                      src={fileUrl(id)}
                      poster={previewUrl(id)}
                      controls
                      preload="metadata"
                      aria-label={`Video ${id}`}
                      onError={() => setUnplayable(true)}
                    />
                  )}
                </div>
              ) : (
              <div
                className={`img-frame${drawMode ? " drawing" : ""}`}
                ref={frame}
                onPointerDown={onDown}
                onPointerMove={onMove}
                onPointerUp={onUp}
                onPointerCancel={onUp}
              >
                <img
                  className={`detail-image${blurred ? " blurred" : ""}`}
                  src={previewUrl(id)}
                  alt={`Artwork ${id}`}
                  draggable={false}
                  onClick={() => blurred && setReveal(true)}
                />
                {!blurred &&
                  data.detections
                    .filter((d) => d.status !== "rejected")
                    .map((d) => {
                      const box: Box = editingBox?.id === d.id ? editingBox.box : { x: d.x, y: d.y, w: d.w, h: d.h };
                      const isActive = activeBox === d.id;
                      return (
                        <div
                          key={d.id}
                          role="button"
                          tabIndex={0}
                          data-testid={`bbox-${d.id}`}
                          className={`bbox status-${d.status}${isActive ? " active" : ""}`}
                          style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` }}
                          onPointerDown={(event) => {
                            if (!drawMode && isActive) startBoxDrag(event, d.id, "move", box);
                          }}
                          onClick={(event) => {
                            event.stopPropagation();
                            if (suppressClick.current || drawMode) return;
                            setActiveBox(isActive ? null : d.id);
                          }}
                          onKeyDown={(event) => {
                            if (event.key === "Enter" || event.key === " ") {
                              event.preventDefault();
                              if (!drawMode) setActiveBox(isActive ? null : d.id);
                            }
                          }}
                          title={d.character ? pretty(d.character) : `Unassigned (${d.status})`}
                        >
                          <span className="bbox-label">
                            {d.is_master ? "★ " : ""}
                            {d.character ? pretty(d.character) : d.status === "ignored" ? "ignored" : "?"}
                            {d.status === "suggested" ? " ?" : ""}
                          </span>
                          {isActive &&
                            !drawMode &&
                            HANDLES.map((h) => (
                              <span
                                key={h}
                                className={`bbox-handle handle-${h}`}
                                data-testid={`bbox-handle-${h}`}
                                aria-label={`Resize ${h}`}
                                onPointerDown={(event) => startBoxDrag(event, d.id, h, box)}
                              />
                            ))}
                        </div>
                      );
                    })}
                {draft && (
                  <div
                    data-testid="bbox-draft"
                    className={`bbox draft${drawing ? " drawing" : ""}`}
                    style={{ left: `${draft.x * 100}%`, top: `${draft.y * 100}%`, width: `${draft.w * 100}%`, height: `${draft.h * 100}%` }}
                    onPointerDown={(event) => {
                      if (!drawing) startBoxDrag(event, "draft", "move", draft);
                    }}
                  >
                    {!drawing &&
                      HANDLES.map((h) => (
                        <span
                          key={h}
                          className={`bbox-handle handle-${h}`}
                          data-testid={`draft-handle-${h}`}
                          aria-label={`Resize draft ${h}`}
                          onPointerDown={(event) => startBoxDrag(event, "draft", h, draft)}
                        />
                      ))}
                  </div>
                )}
                {blurred && (
                  <span className="blur-cover big" onClick={() => setReveal(true)}>
                    {data.rating} · click to reveal
                  </span>
                )}
              </div>
              )}
              {index >= 0 && index < ids.length - 1 && (
                <button className="nav-arrow right" onClick={() => onNavigate(ids[index + 1])} aria-label="Next">
                  ›
                </button>
              )}
              {isVideo ? (
                <VideoPeople
                  imageId={id}
                  detections={data.detections}
                  active={activeBox}
                  hidden={Boolean(blurred)}
                  onPick={(d) => {
                    seek(d.frame_ms);
                    setActiveBox(activeBox === d.id ? null : d.id);
                  }}
                />
              ) : (
              <div className="image-toolbar">
                <button className={`secondary${drawMode ? " on" : ""}`} onClick={() => { setDrawMode(!drawMode); setDrawing(false); setDraft(null); setActiveBox(null); }}>
                  {drawMode ? "Cancel drawing" : "＋ Add missing character"}
                </button>
                <span className="muted">
                  {data.detections.filter((d) => d.status !== "rejected").length} people · click a box to edit, drag to move or resize
                </span>
              </div>
              )}
              {draft && !drawing && draft.w >= MIN_BOX && draft.h >= MIN_BOX && (
                <NewBoxPopover
                  onSave={(name) =>
                    run.mutate(async () => {
                      await post(`/api/images/${id}/detections`, {
                        x: round4(draft.x),
                        y: round4(draft.y),
                        w: round4(draft.w),
                        h: round4(draft.h),
                        name: name || undefined,
                      });
                      setDraft(null);
                      setDrawMode(false);
                      notice(name ? `Added ${name}.` : "Box added; it will be clustered.");
                    })
                  }
                  onCancel={() => setDraft(null)}
                />
              )}
              {activeDetection && (
                <DetectionPopover
                  key={activeDetection.id}
                  detection={activeDetection}
                  onClose={() => setActiveBox(null)}
                  onAction={(fn) => run.mutate(fn)}
                />
              )}
            </div>
            <aside className="detail-info">
              <p className="eyebrow">IMAGE #{id}</p>
              <h2>{data.path?.split(/[\\/]/).pop() || `Artwork ${id}`}</h2>
              <p>
                {data.width} × {data.height} · {isVideo ? `${formatDuration(data.duration_ms)} · ` : ""}
                {formatBytes(data.size_bytes)} · {data.format} ·{" "}
                <span className={`rating r-${data.rating}`}>{data.rating}</span>
                {data.missing && <span className="error"> · file missing</span>}
              </p>
              {data.series && (
                <p className="series-line">
                  <a
                    className="secondary series-link"
                    href={href("series", String(data.series.id))}
                    onClick={followOut}
                    title="See every page of this series, in order"
                  >
                    Series · {data.series.position}/{data.series.size} ›
                  </a>
                  <span className="series-line-title">{data.series.title}</span>
                </p>
              )}
              <FileLocation paths={data.paths} />
              <div className="button-row">
                <button
                  className="secondary"
                  onClick={() => run.mutate(() => post(`/api/images/${id}/favorite?favorite=${!data.favorite}`))}
                >
                  {data.favorite ? "★ Favourited" : "☆ Favourite"}
                </button>
                <a className="secondary" href={fileUrl(id)} target="_blank" rel="noreferrer">
                  Original
                </a>
                <a className="secondary" href={fileUrl(id, true)}>
                  Download
                </a>
                {sauceReady && !isVideo && (
                  <button
                    className="secondary"
                    onClick={() => setFindSourceAsk((n) => n + 1)}
                    title="Look up where this picture was posted (SauceNAO)"
                  >
                    🔎 Find source
                  </button>
                )}
                <button className="secondary danger" onClick={() => setDeleting(true)} title="Delete this artwork from the NAS (Del)">
                  🗑 Delete…
                </button>
              </div>
              {artists.length > 0 && (
                <p className="more-by">
                  More by{" "}
                  {artists.map((a) => (
                    <a key={a.id} href={href("library", "", { q: `artist:${a.name}` })} onClick={followOut}>
                      {pretty(a.name)}
                    </a>
                  ))}
                </p>
              )}
              <form
                className="add-tag"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (!newTag.trim()) return;
                  run.mutate(async () => {
                    await post(`/api/images/${id}/tags`, { name: newTag.trim(), category: newCategory });
                    setNewTag("");
                  });
                }}
              >
                <select value={newCategory} onChange={(e) => setNewCategory(e.target.value)} aria-label="Category">
                  {CATEGORY_ORDER.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
                <TagInput
                  value={newTag}
                  onChange={setNewTag}
                  single
                  placeholder="Add a tag"
                  category={newCategory === "general" ? undefined : newCategory}
                />
                <button className="primary">Add</button>
              </form>
              <div className="tag-groups">
                {CATEGORY_ORDER.filter((c) => data.tags[c]?.length).map((category) => (
                  <div key={category}>
                    <h3>{category}</h3>
                    <div className="tag-cloud">
                      {data.tags[category].map((tag) => (
                        <span className={`chip cat-${category}`} key={`${category}-${tag.id}`}>
                          <a
                            href={href("library", "", {
                              q: ["character", "artist", "series"].includes(category) ? `${category}:${tag.name}` : tag.name,
                            })}
                            onClick={followOut}
                            title={tag.source ? `from ${tag.source}` : undefined}
                          >
                            {pretty(tag.name)}
                          </a>
                          {tag.source !== "implied" && (
                            <button
                              aria-label={`Remove ${tag.name}`}
                              title="Remove (remembered: it will not be re-applied)"
                              onClick={() => run.mutate(() => del(`/api/images/${id}/tags/${tag.id}`))}
                            >
                              ×
                            </button>
                          )}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
                {Object.values(data.suggested_tags).flat().length > 0 && (
                  <div>
                    <h3>suggested (needs review)</h3>
                    <div className="tag-cloud">
                      {Object.values(data.suggested_tags)
                        .flat()
                        .map((tag) => (
                          <span className="chip suggested" key={`s-${tag.id}`}>
                            {pretty(tag.name)}?
                          </span>
                        ))}
                    </div>
                  </div>
                )}
              </div>
              {!isVideo && <SourcesPanel key={id} imageId={id} trigger={findSourceAsk} />}
              {data.versions.length > 0 && (
                <Strip title={`Other versions (${data.versions.length})`} ids={data.versions} onPick={onNavigate} />
              )}
              {data.similar.length > 0 && <Strip title="Visually similar" ids={data.similar} onPick={onNavigate} />}
              {data.collections.length > 0 && <p className="muted">In collections: {data.collections.join(", ")}</p>}
              <details open={exif} onToggle={(e) => setExif((e.currentTarget as HTMLDetailsElement).open)}>
                <summary>File details</summary>
                {data.paths.map((p) => (
                  <p key={p.path} className={p.flag !== "ok" ? "error" : ""} title={p.client_path ? p.path : undefined}>
                    {p.client_path ?? p.path} {p.flag !== "ok" ? `(${p.flag}${p.error ? `: ${p.error}` : ""})` : ""}
                  </p>
                ))}
                <p className="muted">
                  tagger: {data.tag_model ?? "pending"} · detector: {data.detect_model ?? "pending"}
                </p>
                {exif && <pre>{Object.keys(data.exif).length ? JSON.stringify(data.exif, null, 2) : "No embedded metadata."}</pre>}
                <button
                  className="secondary"
                  onClick={() =>
                    run.mutate(async () => {
                      await post(`/api/images/${id}/reprocess?stages=tag&stages=detect`);
                      notice("Re-processing queued.");
                    })
                  }
                >
                  Re-run tagging + detection
                </button>
              </details>
            </aside>
          </>
        )}
      </section>
      {deleting && <DeleteDialog ids={[id]} onCancel={() => setDeleting(false)} onDone={() => onDeleted(id)} />}
    </div>
  );
}

const VIEWER_STATE = "artworkViewer";

/**
 * Back (Android's back gesture, the browser button) closes the viewer instead of leaving the page.
 * Opening pushes one history entry with the same URL, so the hash router sees no change; Back pops it and
 * closes. Closing any other way (✕, Esc, a click beside it) pops that entry again. Next/previous keep the
 * same entry. Returns `leaveTo(hash)`: close and go to another page, replacing the viewer's entry.
 */
function useBackCloses(onClose: () => void) {
  const close = useRef(onClose);
  close.current = onClose;
  const [token] = useState(() => `${Date.now()}.${Math.random()}`);
  const mounted = useRef(0);
  const onEntry = () => {
    const current: unknown = window.history.state;
    return typeof current === "object" && current !== null && (current as Record<string, unknown>)[VIEWER_STATE] === token;
  };

  useEffect(() => {
    mounted.current += 1;
    if (!onEntry()) {
      const current: unknown = window.history.state;
      const base = typeof current === "object" && current !== null ? current : {};
      window.history.pushState({ ...base, [VIEWER_STATE]: token }, "", window.location.href);
    }
    const onPop = () => {
      if (!onEntry()) close.current();
    };
    window.addEventListener("popstate", onPop);
    return () => {
      window.removeEventListener("popstate", onPop);
      mounted.current -= 1;
      // A tick later, because React's StrictMode unmounts and remounts at once in development.
      window.setTimeout(() => {
        if (mounted.current === 0 && onEntry()) window.history.back();
      }, 0);
    };
  }, []); // once per opening: moving to another picture keeps the entry

  return (hash: string) => {
    const replace = onEntry();
    close.current();
    if (replace) window.location.replace(hash);
    else window.location.hash = hash;
  };
}

const MAX_ZOOM = 5;
const DOUBLE_TAP_ZOOM = 2.5;

type Gesture =
  | { kind: "pending" | "pan" | "swipe" | "scroll"; startX: number; startY: number; x: number; y: number; time: number }
  | { kind: "pinch"; distance: number; scale: number; px: number; py: number };

/**
 * Touch gestures on the picture: swipe left or right for the next or previous one, pinch or double-tap
 * to zoom, drag to pan while zoomed. Vertical swipes stay native scrolling (touch-action: pan-y in
 * pwa.css). The transform is written straight to the frame, so a gesture doesn't re-render the viewer
 * on every touchmove. Returns whether the picture is zoomed in.
 */
function useTouchViewer({
  wrap,
  frame,
  enabled,
  resetKey,
  onSwipe,
}: {
  wrap: RefObject<HTMLElement>;
  frame: RefObject<HTMLElement>;
  enabled: boolean;
  resetKey: unknown;
  /** 1 = next, -1 = previous; false when there is none. */
  onSwipe: (step: 1 | -1) => boolean;
}) {
  const [zoomed, setZoomed] = useState(false);
  const swipe = useRef(onSwipe);
  swipe.current = onSwipe;

  useEffect(() => {
    const area = wrap.current;
    const el = frame.current;
    if (!enabled || !area || !el) return;
    // translate(x, y) scale(scale), transform-origin at the frame's top left
    let scale = 1;
    let x = 0;
    let y = 0;
    let gesture: Gesture | null = null;
    let lastTap = { time: 0, x: 0, y: 0 };

    const apply = (animate: boolean) => {
      el.style.transition = animate ? "transform 0.2s ease-out" : "none";
      el.style.transform = scale === 1 && x === 0 && y === 0 ? "" : `translate(${x}px, ${y}px) scale(${scale})`;
      setZoomed(scale > 1);
    };
    /** Where the untransformed frame's top left corner is on screen. */
    const origin = () => {
      const box = area.getBoundingClientRect();
      return { left: box.left + area.clientLeft + el.offsetLeft, top: box.top + area.clientTop + el.offsetTop };
    };
    /** Keep the zoomed picture covering its own box. */
    const clamp = () => {
      x = Math.min(0, Math.max(el.offsetWidth * (1 - scale), x));
      y = Math.min(0, Math.max(el.offsetHeight * (1 - scale), y));
    };
    const zoomTo = (next: number, clientX: number, clientY: number) => {
      const o = origin();
      const px = (clientX - o.left - x) / scale;
      const py = (clientY - o.top - y) / scale;
      scale = next;
      x = clientX - o.left - scale * px;
      y = clientY - o.top - scale * py;
    };
    const reset = () => {
      scale = 1;
      x = 0;
      y = 0;
    };
    const settleZoom = () => {
      if (scale < 1.1) reset();
      else {
        scale = Math.min(scale, MAX_ZOOM);
        clamp();
      }
      apply(true);
    };
    const prevent = (event: TouchEvent) => {
      if (event.cancelable) event.preventDefault();
    };
    const single = (touch: Touch, time: number, kind: "pending" | "pan" = "pending"): Gesture => ({
      kind,
      startX: touch.clientX,
      startY: touch.clientY,
      x,
      y,
      time,
    });

    const onStart = (event: TouchEvent) => {
      if ((event.target as Element).closest(".popover, .image-toolbar, .bbox.active, .bbox.draft, .bbox-handle, input, select, textarea")) {
        gesture = null;
        return;
      }
      el.style.transition = "none";
      if (event.touches.length >= 2) {
        const [a, b] = [event.touches[0], event.touches[1]];
        const midX = (a.clientX + b.clientX) / 2;
        const midY = (a.clientY + b.clientY) / 2;
        if (gesture?.kind === "swipe") x = 0;
        const o = origin();
        gesture = {
          kind: "pinch",
          distance: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) || 1,
          scale,
          px: (midX - o.left - x) / scale,
          py: (midY - o.top - y) / scale,
        };
      } else if (event.touches.length === 1) {
        gesture = single(event.touches[0], event.timeStamp);
      }
    };

    const onMove = (event: TouchEvent) => {
      if (!gesture) return;
      if (gesture.kind === "pinch") {
        if (event.touches.length < 2) return;
        const [a, b] = [event.touches[0], event.touches[1]];
        const o = origin();
        scale = Math.min(MAX_ZOOM * 1.2, Math.max(0.8, (gesture.scale * Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)) / gesture.distance));
        x = (a.clientX + b.clientX) / 2 - o.left - scale * gesture.px;
        y = (a.clientY + b.clientY) / 2 - o.top - scale * gesture.py;
        apply(false);
        prevent(event);
        return;
      }
      const touch = event.touches[0];
      const dx = touch.clientX - gesture.startX;
      const dy = touch.clientY - gesture.startY;
      if (gesture.kind === "pending") {
        if (Math.hypot(dx, dy) < 10) return; // still a tap
        gesture.kind = scale > 1 ? "pan" : Math.abs(dx) > Math.abs(dy) ? "swipe" : "scroll";
      }
      if (gesture.kind === "pan") {
        x = gesture.x + dx;
        y = gesture.y + dy;
        clamp();
        apply(false);
        prevent(event);
      } else if (gesture.kind === "swipe") {
        x = dx; // the picture follows the finger
        apply(false);
        prevent(event);
      }
    };

    const onEnd = (event: TouchEvent) => {
      if (!gesture) return;
      if (gesture.kind === "pinch") {
        if (event.touches.length === 1) gesture = single(event.touches[0], event.timeStamp, "pan");
        else if (event.touches.length === 0) {
          gesture = null;
          settleZoom();
        }
        return;
      }
      if (event.touches.length > 0) return;
      const touch = event.changedTouches[0];
      const dx = touch.clientX - gesture.startX;
      const dy = touch.clientY - gesture.startY;
      if (gesture.kind === "swipe") {
        x = 0;
        const far = Math.abs(dx) > Math.max(48, area.clientWidth * 0.12) && Math.abs(dx) > Math.abs(dy) * 1.2;
        apply(!(far && swipe.current(dx < 0 ? 1 : -1))); // a new picture appears in place; otherwise spring back
      } else if (gesture.kind === "pan") {
        settleZoom(); // after a pinch the last finger may lift below 1x
      } else if (gesture.kind === "pending" && event.timeStamp - gesture.time < 300 && !(event.target as Element).closest("button, a")) {
        const again = event.timeStamp - lastTap.time < 350 && Math.hypot(touch.clientX - lastTap.x, touch.clientY - lastTap.y) < 40;
        if (again) {
          prevent(event);
          if (scale > 1) reset();
          else {
            zoomTo(DOUBLE_TAP_ZOOM, touch.clientX, touch.clientY);
            clamp();
          }
          apply(true);
          lastTap = { time: 0, x: 0, y: 0 };
        } else lastTap = { time: event.timeStamp, x: touch.clientX, y: touch.clientY };
      }
      gesture = null;
    };

    const onCancel = () => {
      if (gesture?.kind === "pinch") settleZoom();
      else if (gesture?.kind === "swipe") {
        x = 0;
        apply(true);
      }
      gesture = null;
    };

    area.addEventListener("touchstart", onStart, { passive: true });
    area.addEventListener("touchmove", onMove, { passive: false });
    area.addEventListener("touchend", onEnd, { passive: false });
    area.addEventListener("touchcancel", onCancel);
    return () => {
      area.removeEventListener("touchstart", onStart);
      area.removeEventListener("touchmove", onMove);
      area.removeEventListener("touchend", onEnd);
      area.removeEventListener("touchcancel", onCancel);
      el.style.transform = "";
      el.style.transition = "";
      setZoomed(false);
    };
  }, [enabled, resetKey, wrap, frame]);

  return zoomed;
}

/** People found in a video's sampled frames, in order; a click jumps the player there. */
function VideoPeople({
  imageId,
  detections,
  active,
  hidden,
  onPick,
}: {
  imageId: number;
  detections: DetectionItem[];
  active: number | null;
  hidden: boolean;
  onPick: (d: DetectionItem) => void;
}) {
  const people = detections
    .filter((d) => d.status !== "rejected")
    .sort((a, b) => (a.frame_ms ?? 0) - (b.frame_ms ?? 0));
  return (
    <div className="video-people" data-testid="video-people">
      <span className="muted">
        {people.length
          ? `${people.length} people found in ${new Set(people.map((d) => d.frame_ms)).size} scenes · click one to jump there`
          : "No people found in the sampled frames."}
      </span>
      {!hidden && (
        <div className="video-people-strip">
          {people.map((d) => (
            <button
              key={d.id}
              className={`video-person status-${d.status}${active === d.id ? " active" : ""}`}
              onClick={() => onPick(d)}
              title={d.character ? pretty(d.character) : `Unassigned (${d.status})`}
            >
              <img src={cropUrl(imageId, d.id, 160)} alt="" loading="lazy" />
              <span>
                {formatDuration(d.frame_ms)} · {d.character ? pretty(d.character) : "?"}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Where the file is, as your PC sees it (Settings -> Library -> "On my PC"), with Copy. */
function FileLocation({ paths }: { paths: ImageDetail["paths"] }) {
  const notice = useNotice();
  const live = paths.find((p) => p.flag === "ok") ?? paths[0];
  if (!live?.client_path) return null;
  const where = live.client_path;
  return (
    <p className="file-location" title={live.path}>
      <span className="muted">On your PC:</span> <code>{where}</code>{" "}
      <button
        className="link"
        onClick={() => void copyText(where).then((ok) => notice(ok ? "Path copied." : "Could not copy; select the path and copy it."))}
      >
        Copy
      </button>
    </p>
  );
}

function Strip({ title, ids, onPick }: { title: string; ids: number[]; onPick: (id: number) => void }) {
  const safe = useSafeMode();
  return (
    <div className="strip">
      <h3>{title}</h3>
      <div className="strip-row">
        {ids.slice(0, 12).map((other) => (
          <button key={other} onClick={() => onPick(other)}>
            <img loading="lazy" src={thumbUrl(other)} alt={`Image ${other}`} className={safe.enabled ? "blurred" : ""} />
          </button>
        ))}
      </div>
    </div>
  );
}

function NewBoxPopover({ onSave, onCancel }: { onSave: (name: string) => void; onCancel: () => void }) {
  const [name, setName] = useState("");
  return (
    <div className="popover" data-testid="new-box-popover">
      <b>Who is this?</b>
      <p className="muted">Drag the box or its handles to adjust before saving.</p>
      <TagInput value={name} onChange={setName} single category="character" placeholder="character name (optional)" autoFocus onSubmit={(v) => onSave(v.trim())} />
      <div className="button-row">
        <button className="primary" onClick={() => onSave(name.trim())}>
          Save box
        </button>
        <button className="clear" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  );
}

function DetectionPopover({
  detection,
  onClose,
  onAction,
}: {
  detection: DetectionItem;
  onClose: () => void;
  onAction: (fn: () => Promise<unknown>) => void;
}) {
  const notice = useNotice();
  const [name, setName] = useState("");
  const decide = (body: Record<string, unknown>) =>
    onAction(async () => {
      await post(`/api/detections/${detection.id}/decision`, body);
      onClose();
    });
  const toggleMaster = () =>
    onAction(async () => {
      const next = !detection.is_master;
      await post(`/api/detections/${detection.id}/master`, { is_master: next, rerun: true });
      notice(
        next
          ? "Marked as master reference picture; re-running character images."
          : "Removed master status; re-running character images.",
      );
      onClose();
    });
  return (
    <div className="popover">
      <div className="popover-head">
        <b>
          {detection.is_master ? "★ " : ""}
          {detection.character ? pretty(detection.character) : "Unknown character"}
        </b>
        <span className={`status-pill s-${detection.status}`}>{detection.status}</span>
        <button className="clear" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>
      <p className="muted">
        {detection.detector === "manual" ? "drawn by hand" : `detector ${((detection.detector_score ?? 0) * 100).toFixed(0)}%`}
        {detection.confidence ? ` · match ${(detection.confidence * 100).toFixed(0)}%` : ""}
        {detection.is_master ? " · master reference" : ""}
        {detection.weak_label ? ` · WD14 thinks: ${pretty(detection.weak_label)}` : ""}
      </p>
      <TagInput
        value={name}
        onChange={setName}
        single
        category="character"
        placeholder="assign to character…"
        autoFocus
        onSubmit={(v) => v.trim() && decide({ action: "accept", name: v.trim() })}
      />
      <div className="button-row wrap">
        {name.trim() && (
          <button className="primary" onClick={() => decide({ action: "accept", name: name.trim() })}>
            Assign
          </button>
        )}
        {detection.status === "suggested" && detection.character && (
          <button className="primary" onClick={() => decide({ action: "accept" })}>
            ✓ Yes, {pretty(detection.character)}
          </button>
        )}
        {detection.character_tag_id != null && (
          <button
            className="secondary"
            onClick={toggleMaster}
            title="Master pictures carry higher weight when recognising this character and trigger a re-run of its images"
          >
            {detection.is_master ? "★ Remove master" : "★ Set as master"}
          </button>
        )}
        <button className="secondary" onClick={() => decide({ action: "reject" })} title="Not a character / false detection">
          Not a character
        </button>
        <button className="secondary" onClick={() => decide({ action: "ignore" })} title="A real person, but an extra">
          Ignore
        </button>
        {detection.status !== "unassigned" && (
          <button className="secondary" onClick={() => decide({ action: "undo" })} title="Back to the unassigned pool">
            Undo
          </button>
        )}
        <button
          className="clear danger"
          onClick={() =>
            onAction(async () => {
              await del(`/api/detections/${detection.id}`);
              onClose();
            })
          }
        >
          Delete box
        </button>
      </div>
    </div>
  );
}

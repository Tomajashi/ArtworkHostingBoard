import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MouseEvent as ReactMouseEvent, useEffect, useRef, useState } from "react";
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
  post,
  pretty,
  ratingAbove,
  thumbUrl,
} from "../api";
import { useNotice } from "../notice";
import { href, searchFor } from "../router";
import { useSafeMode } from "../safe";
import { DeleteDialog } from "./DeleteDialog";
import { SourcesPanel, useSauceReady } from "./SauceNao";
import { TagInput } from "./TagInput";

type Box = { x: number; y: number; w: number; h: number };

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
  const [draft, setDraft] = useState<Box | null>(null);
  const [activeBox, setActiveBox] = useState<number | null>(null);
  const [newTag, setNewTag] = useState("");
  const [newCategory, setNewCategory] = useState("general");
  const [reveal, setReveal] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [unplayable, setUnplayable] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLVideoElement>(null);
  const start = useRef<{ x: number; y: number } | null>(null);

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
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (["INPUT", "VIDEO"].includes((event.target as HTMLElement)?.tagName)) return;  // arrows seek a video
      if (event.key === "Escape") onClose();
      if (event.key === "Delete") setDeleting(true);
      if (event.key === "ArrowRight" && index >= 0 && index < ids.length - 1) onNavigate(ids[index + 1]);
      if (event.key === "ArrowLeft" && index > 0) onNavigate(ids[index - 1]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onNavigate, ids, index]);
  useEffect(() => {
    setActiveBox(null);
    setDraft(null);
    setReveal(false);
    setDeleting(false);
    setUnplayable(false);
  }, [id]);

  const point = (event: ReactMouseEvent) => {
    const rect = frame.current!.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    };
  };
  const onDown = (event: ReactMouseEvent) => {
    if (!drawMode) return;
    event.preventDefault();
    start.current = point(event);
    setDraft({ ...start.current, w: 0, h: 0 });
  };
  const onMove = (event: ReactMouseEvent) => {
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
    start.current = null;
    if (draft && (draft.w < 0.02 || draft.h < 0.02)) setDraft(null);
  };

  const data = detail.data;
  const blurred =
    !reveal && data && safe.enabled && safe.style === "blur" && ratingAbove(data.rating, safe.ceiling);
  const artists = data?.tags.artist ?? [];
  const activeDetection = data?.detections.find((d) => d.id === activeBox) ?? null;
  const isVideo = data?.media_kind === "video";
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
      <section className="detail-modal" role="dialog" aria-label={`Image ${id}`}>
        <button className="modal-close" onClick={onClose} aria-label="Close">
          ×
        </button>
        {detail.isLoading && <div className="center">Loading image…</div>}
        {detail.isError && <p className="error">{detail.error.message}</p>}
        {data && (
          <>
            <div className={`detail-image-wrap${isVideo ? " video" : ""}`}>
              {index > 0 && (
                <button className="nav-arrow left" onClick={() => onNavigate(ids[index - 1])} aria-label="Previous">
                  ‹
                </button>
              )}
              {isVideo ? (
                <div className="video-frame">
                  {blurred ? (
                    <span className="blur-cover big" onClick={() => setReveal(true)}>
                      {data.rating} · click to reveal
                    </span>
                  ) : unplayable ? (
                    <div className="video-unplayable">
                      <img className="detail-image" src={thumbUrl(id, 1280)} alt={`Video ${id}`} />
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
                      poster={thumbUrl(id, 1280)}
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
                onMouseDown={onDown}
                onMouseMove={onMove}
                onMouseUp={onUp}
                onMouseLeave={onUp}
              >
                <img
                  className={`detail-image${blurred ? " blurred" : ""}`}
                  src={thumbUrl(id, 1280)}
                  alt={`Artwork ${id}`}
                  draggable={false}
                  onClick={() => blurred && setReveal(true)}
                />
                {!blurred &&
                  data.detections
                    .filter((d) => d.status !== "rejected")
                    .map((d) => (
                      <button
                        key={d.id}
                        className={`bbox status-${d.status}${activeBox === d.id ? " active" : ""}`}
                        style={{ left: `${d.x * 100}%`, top: `${d.y * 100}%`, width: `${d.w * 100}%`, height: `${d.h * 100}%` }}
                        onClick={(event) => {
                          event.stopPropagation();
                          if (!drawMode) setActiveBox(activeBox === d.id ? null : d.id);
                        }}
                        title={d.character ? pretty(d.character) : `Unassigned (${d.status})`}
                      >
                        <span className="bbox-label">
                          {d.character ? pretty(d.character) : d.status === "ignored" ? "ignored" : "?"}
                          {d.status === "suggested" ? " ?" : ""}
                        </span>
                      </button>
                    ))}
                {draft && (
                  <div
                    className="bbox draft"
                    style={{ left: `${draft.x * 100}%`, top: `${draft.y * 100}%`, width: `${draft.w * 100}%`, height: `${draft.h * 100}%` }}
                  />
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
                <button className={`secondary${drawMode ? " on" : ""}`} onClick={() => { setDrawMode(!drawMode); setDraft(null); setActiveBox(null); }}>
                  {drawMode ? "Cancel drawing" : "＋ Add missing character"}
                </button>
                <span className="muted">
                  {data.detections.filter((d) => d.status !== "rejected").length} people · click a box to fix it
                </span>
              </div>
              )}
              {draft && !start.current && draft.w > 0.02 && (
                <NewBoxPopover
                  onSave={(name) =>
                    run.mutate(async () => {
                      await post(`/api/images/${id}/detections`, { ...draft, name: name || undefined });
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
                    onClick={onClose}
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
                    <a key={a.id} href="#" onClick={(e) => { e.preventDefault(); onClose(); searchFor(`artist:${a.name}`); }}>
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
                            href="#"
                            onClick={(e) => {
                              e.preventDefault();
                              onClose();
                              searchFor(["character", "artist", "series"].includes(category) ? `${category}:${tag.name}` : tag.name);
                            }}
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
              {!isVideo && <SourcesPanel imageId={id} trigger={findSourceAsk} />}
              {data.versions.length > 0 && (
                <Strip title={`Other versions (${data.versions.length})`} ids={data.versions} onPick={onNavigate} />
              )}
              {data.similar.length > 0 && <Strip title="Visually similar" ids={data.similar} onPick={onNavigate} />}
              {data.collections.length > 0 && <p className="muted">In collections: {data.collections.join(", ")}</p>}
              <details onToggle={(e) => (e.currentTarget as HTMLDetailsElement).open && setExif(true)}>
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
  return (
    <div className="strip">
      <h3>{title}</h3>
      <div className="strip-row">
        {ids.slice(0, 12).map((other) => (
          <button key={other} onClick={() => onPick(other)}>
            <img loading="lazy" src={thumbUrl(other)} alt={`Image ${other}`} />
          </button>
        ))}
      </div>
    </div>
  );
}

function NewBoxPopover({ onSave, onCancel }: { onSave: (name: string) => void; onCancel: () => void }) {
  const [name, setName] = useState("");
  return (
    <div className="popover">
      <b>Who is this?</b>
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
  const [name, setName] = useState("");
  const decide = (body: Record<string, unknown>) =>
    onAction(async () => {
      await post(`/api/detections/${detection.id}/decision`, body);
      onClose();
    });
  return (
    <div className="popover">
      <div className="popover-head">
        <b>{detection.character ? pretty(detection.character) : "Unknown character"}</b>
        <span className={`status-pill s-${detection.status}`}>{detection.status}</span>
        <button className="clear" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>
      <p className="muted">
        {detection.detector === "manual" ? "drawn by hand" : `detector ${((detection.detector_score ?? 0) * 100).toFixed(0)}%`}
        {detection.confidence ? ` · match ${(detection.confidence * 100).toFixed(0)}%` : ""}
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

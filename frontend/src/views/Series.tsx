import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { api, del, ImageItem, patch, post, pretty, previewUrl, put, ratingAbove, SeriesDetail, SeriesListPage, thumbUrl } from "../api";
import { DeleteDialog } from "../components/DeleteDialog";
import { FindSourcesButton } from "../components/SauceNao";
import { TagInput } from "../components/TagInput";
import { useNotice } from "../notice";
import { noShiftTextSelect, useRangeSelect } from "../rangeSelect";
import { href, navigate } from "../router";
import { useSafeMode } from "../safe";
import { useDebouncedValue } from "../useDebounce";

/** `ids` with `id` moved to index `to` (the others keep their order). */
export function moveTo(ids: number[], id: number, to: number): number[] {
  const rest = ids.filter((x) => x !== id);
  rest.splice(Math.max(0, Math.min(to, rest.length)), 0, id);
  return rest;
}

/** `set` with `id` added, or taken out when it was in. */
function toggled(set: Set<number>, id: number): Set<number> {
  const next = new Set(set);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return next;
}

const fileName = (image: ImageItem) => image.path?.split(/[\\/]/).pop() ?? `#${image.id}`;

function parseCharacters(raw: string): string[] {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

/** `set` with every id in `ids` added (`on`) or taken out. */
function setAll(set: Set<number>, ids: number[], on: boolean): Set<number> {
  const next = new Set(set);
  for (const id of ids) {
    if (on) next.add(id);
    else next.delete(id);
  }
  return next;
}

type Drag = { from: number; at: number; on: boolean; base: Set<number>; x: number; y: number };

/**
 * Page thumbnails to tick, for taking out or deleting many at once. A click ticks one page;
 * dragging the mouse across pages ticks the whole run (starting on a ticked page unticks it)
 * and scrolls at the window's edges; Shift-click ticks or unticks everything between.
 */
function PagePicker({
  images,
  picked,
  onPick,
  blurred,
}: {
  images: ImageItem[];
  picked: Set<number>;
  onPick: (next: Set<number>) => void;
  blurred: (image: ImageItem) => boolean;
}) {
  const ids = images.map((image) => image.id);
  const anchor = useRef<number | null>(null); // index of the last page clicked, for Shift-click
  const drag = useRef<Drag | null>(null);
  const pressed = useRef<number | null>(null); // page a mouse press already ticked; its click is skipped
  const latest = useRef({ ids, onPick });
  latest.current = { ids, onPick };

  useEffect(() => {
    let frame = 0;
    // the run from where the drag started to the page under the pointer, on top of what was ticked before
    const paint = () => {
      const d = drag.current;
      if (!d) return;
      // looks through the selection bar, which sits over the bottom edge where the page scrolls
      const card = document
        .elementsFromPoint(d.x, d.y)
        .map((element) => element.closest<HTMLElement>("[data-page-index]"))
        .find(Boolean);
      if (!card) return;
      const to = Number(card.dataset.pageIndex);
      if (to === d.at) return;
      d.at = to;
      const run = latest.current.ids.slice(Math.min(d.from, to), Math.max(d.from, to) + 1);
      latest.current.onPick(setAll(d.base, run, d.on));
    };
    const scroll = () => {
      frame = 0;
      const d = drag.current;
      if (!d) return;
      const edge = 90;
      const by = d.y > window.innerHeight - edge ? d.y - (window.innerHeight - edge) : d.y < edge ? d.y - edge : 0;
      if (by) {
        window.scrollBy(0, Math.round(by / 3));
        paint();
      }
      frame = requestAnimationFrame(scroll);
    };
    const end = () => {
      drag.current = null;
      cancelAnimationFrame(frame);
      frame = 0;
    };
    const move = (event: PointerEvent) => {
      const d = drag.current;
      if (!d) return;
      if (event.buttons === 0) return end(); // released outside the window
      d.x = event.clientX;
      d.y = event.clientY;
      paint();
      if (!frame) frame = requestAnimationFrame(scroll);
    };
    const key = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, textarea, select, [contenteditable]") || document.querySelector('[role="dialog"]')) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
        event.preventDefault();
        latest.current.onPick(new Set(latest.current.ids));
      } else if (event.key === "Escape") {
        latest.current.onPick(new Set());
      }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
    window.addEventListener("keydown", key);
    return () => {
      end();
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      window.removeEventListener("keydown", key);
    };
  }, []);

  return (
    <div className="simple-grid series-arrange series-picker">
      {images.map((image, index) => {
        const on = picked.has(image.id);
        return (
          <button
            key={image.id}
            type="button"
            role="checkbox"
            aria-checked={on}
            aria-label={`Page ${index + 1}`}
            title={image.path ?? `Image ${image.id}`}
            className={`art-card series-pick${on ? " selected" : ""}`}
            data-testid="series-pick"
            data-page-index={index}
            onPointerDown={(event) => {
              pressed.current = null;
              // touch keeps scrolling the page; a tap still ticks through onClick
              if (event.pointerType !== "mouse" || event.button !== 0 || event.shiftKey || event.ctrlKey || event.metaKey) return;
              event.preventDefault(); // no text selection or image drag while painting
              drag.current = { from: index, at: index, on: !on, base: picked, x: event.clientX, y: event.clientY };
              onPick(setAll(picked, [image.id], !on));
              anchor.current = index;
              pressed.current = image.id;
            }}
            onClick={(event) => {
              if (event.detail > 0 && pressed.current === image.id) {
                pressed.current = null;
                return;
              }
              if (event.shiftKey && anchor.current !== null) {
                // the run takes the anchor's state (rangePick's rule); the anchor stays
                const run = ids.slice(Math.min(anchor.current, index), Math.max(anchor.current, index) + 1);
                onPick(setAll(picked, run, picked.has(ids[anchor.current])));
                return;
              }
              onPick(toggled(picked, image.id));
              anchor.current = index;
            }}
          >
            <img loading="lazy" src={thumbUrl(image.id)} alt="" draggable={false} className={blurred(image) ? "blurred" : ""} />
            <span className="series-card-number">{index + 1}</span>
            <span className={`check${on ? " on" : ""}`} aria-hidden="true">
              {on ? "✓" : ""}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/**
 * One series, read top to bottom. "Select pages" shows thumbnails to tick many at once;
 * "Arrange pages" reorders (drag or ↑ ↓) and takes pictures out.
 */
export function SeriesPage({ id, onOpen }: { id: number; onOpen: (id: number, ids: number[]) => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const safe = useSafeMode();
  const key = ["series", id];
  const [mode, setMode] = useState<"read" | "select" | "arrange">("read");
  const arranging = mode === "arrange";
  const selecting = mode === "select";
  const [title, setTitle] = useState<string | null>(null); // non-null while renaming
  const [revealed, setRevealed] = useState<Set<number>>(new Set());
  const [dragging, setDragging] = useState<number | null>(null);
  const [over, setOver] = useState<number | null>(null);
  const [picked, setPicked] = useState<Set<number>>(new Set()); // ticked pages
  const [deleting, setDeleting] = useState<number[] | null>(null);
  const [seriesChar, setSeriesChar] = useState("");
  const [pageChar, setPageChar] = useState("");
  const series = useQuery({ queryKey: key, queryFn: () => api<SeriesDetail>(`/api/series/${id}`) });
  const pickPage = useRangeSelect(series.data?.images.map((image) => image.id) ?? [], picked, setPicked);

  const show = (data: SeriesDetail) => {
    qc.setQueryData(key, data);
    void qc.invalidateQueries({ queryKey: ["image"] }); // "Series · 3/12" in the detail view
  };
  const reorder = useMutation({
    scope: { id: `series-order-${id}` },
    mutationFn: (ids: number[]) => put<SeriesDetail>(`/api/series/${id}/order`, { image_ids: ids }),
    // show the new order at once; quick ↑ ↓ clicks each send the whole order
    onMutate: (ids) => {
      const before = qc.getQueryData<SeriesDetail>(key);
      if (before) {
        const byId = new Map(before.images.map((image) => [image.id, image]));
        const images = ids.map((i) => byId.get(i)).filter((image): image is ImageItem => Boolean(image));
        qc.setQueryData<SeriesDetail>(key, { ...before, custom_order: true, images });
      }
      return { before };
    },
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["image"] }),
    onError: (e, _ids, context) => {
      if (context?.before) qc.setQueryData(key, context.before);
      notice(e.message);
    },
  });
  const takeOut = useMutation({
    mutationFn: (ids: number[]) => post<SeriesDetail>(`/api/series/${id}/images/remove`, { image_ids: ids }),
    onSuccess: (data) => {
      show(data);
      notice("Taken out of the series. The board remembers and won't add it back.");
    },
    onError: (e) => notice(e.message),
  });
  const putBack = useMutation({
    mutationFn: (ids: number[]) => post<SeriesDetail>(`/api/series/${id}/images`, { image_ids: ids }),
    onSuccess: (data) => {
      show(data);
      notice("Put back at the end of the series.");
    },
    onError: (e) => notice(e.message),
  });
  const rename = useMutation({
    mutationFn: (value: string) => patch<SeriesDetail>(`/api/series/${id}`, { title: value }),
    onSuccess: (data) => {
      show(data);
      setTitle(null);
    },
    onError: (e) => notice(e.message),
  });
  const dissolve = useMutation({
    mutationFn: () => del(`/api/series/${id}`),
    onSuccess: () => {
      qc.removeQueries({ queryKey: key });
      void qc.invalidateQueries({ queryKey: ["image"] });
      notice("No longer a series. The pictures stay in your library.");
      navigate("library");
    },
    onError: (e) => notice(e.message),
  });
  const assignCharacters = useMutation({
    mutationFn: ({ characters, imageIds }: { characters: string[]; imageIds?: number[] }) =>
      post<{ applied: number; images: number; characters: Array<{ id: number; name: string }> }>(
        `/api/series/${id}/characters`,
        { characters, ...(imageIds ? { image_ids: imageIds } : {}) },
      ),
    onSuccess: (r, { imageIds }) => {
      if (imageIds) setPageChar("");
      else setSeriesChar("");
      void qc.invalidateQueries({ queryKey: key });
      for (const k of ["image", "search", "characters", "character", "tags"]) void qc.invalidateQueries({ queryKey: [k] });
      const names = r.characters.map((c) => pretty(c.name)).join(", ");
      const pages = r.images === 1 ? "1 page" : `${r.images} pages`;
      notice(`Assigned ${names} to ${pages}.`);
    },
    onError: (e) => notice(e.message),
  });
  const removeCharacter = useMutation({
    mutationFn: ({ tagId }: { tagId: number; label: string }) =>
      post<{ removed: number; images: number; characters: Array<{ id: number; name: string }> }>(
        `/api/series/${id}/characters/remove`,
        { tag_ids: [tagId] },
      ),
    onSuccess: (r, { label }) => {
      void qc.invalidateQueries({ queryKey: key });
      for (const k of ["image", "search", "characters", "character", "tags"]) void qc.invalidateQueries({ queryKey: [k] });
      const pages = r.images === 1 ? "1 page" : `${r.images} pages`;
      notice(`Removed ${label} from ${pages}; it will not be re-applied.`);
    },
    onError: (e) => notice(e.message),
  });
  const submitSeriesCharacters = (raw: string) => {
    const characters = parseCharacters(raw);
    if (characters.length) assignCharacters.mutate({ characters });
  };
  const submitPageCharacters = (raw: string) => {
    const characters = parseCharacters(raw);
    const selectedIds = ids.filter((i) => picked.has(i));
    if (characters.length && selectedIds.length) assignCharacters.mutate({ characters, imageIds: selectedIds });
  };

  const d = series.data;
  if (!d) return <section className="content">{series.isError ? <p className="error">{series.error.message}</p> : <p className="muted">Loading…</p>}</section>;
  const ids = d.images.map((image) => image.id);
  const covered = (image: ImageItem) => safe.enabled && ratingAbove(image.rating, safe.ceiling) && !revealed.has(image.id);
  const move = (imageId: number, to: number) => {
    if (to >= 0 && to < ids.length && ids.indexOf(imageId) !== to) reorder.mutate(moveTo(ids, imageId, to));
  };
  const endDrag = () => {
    setDragging(null);
    setOver(null);
  };

  return (
    <section className="content series-view">
      <a href={href("series")} className="back">
        ‹ Series
      </a>
      <div className="section-heading">
        <div className="series-heading">
          <p className="eyebrow">SERIES · {d.kind === "auto" ? "FOUND BY THE BOARD" : "MADE BY HAND"}</p>
          {title === null ? (
            <h1>{d.title || "Untitled series"}</h1>
          ) : (
            <form
              className="rename-form"
              onSubmit={(event) => {
                event.preventDefault();
                if (title.trim()) rename.mutate(title.trim());
              }}
            >
              <input value={title} onChange={(e) => setTitle(e.target.value)} aria-label="Series title" maxLength={256} autoFocus />
              <button className="primary" disabled={!title.trim() || rename.isPending}>
                Save
              </button>
              <button type="button" className="clear" onClick={() => setTitle(null)}>
                Cancel
              </button>
            </form>
          )}
          <p>
            {d.size} {d.size === 1 ? "picture" : "pictures"} ·{" "}
            {d.custom_order ? "in your order" : "ordered by page number, then file date"}
          </p>
        </div>
        <div className="button-row wrap">
          {title === null && (
            <button className="secondary" onClick={() => setTitle(d.title)}>
              Rename
            </button>
          )}
          <button className={`secondary${selecting ? " on" : ""}`} aria-pressed={selecting} onClick={() => setMode(selecting ? "read" : "select")}>
            {selecting ? "Done selecting" : "Select pages"}
          </button>
          <button className={`secondary${arranging ? " on" : ""}`} aria-pressed={arranging} onClick={() => setMode(arranging ? "read" : "arrange")}>
            {arranging ? "Done arranging" : "Arrange pages"}
          </button>
          <button
            className="secondary danger"
            disabled={dissolve.isPending}
            onClick={() => window.confirm("These pictures are not a series? They stay in your library; only the grouping goes.") && dissolve.mutate()}
          >
            Not a series
          </button>
        </div>
      </div>
      {d.size < 2 && <p className="muted">Fewer than two pictures are left, so this series no longer shows on its pictures.</p>}
      {d.size > 0 && (
        <div className="series-characters-box">
          {(d.characters ?? []).length > 0 && (
            <div className="chip-list series-characters" aria-label="Characters in this series">
              <span className="muted">Characters in series:</span>
              {(d.characters ?? []).map((c) => {
                const label = pretty(c.display_name || c.name);
                return (
                  <span key={c.id} className="chip cat-character" data-testid="series-character-chip">
                    <a href={href("character", String(c.id))} title={`Open ${label} (on ${c.count} of ${d.size} pages)`}>
                      {label} <small className="muted">{c.count}/{d.size}</small>
                    </a>
                    <button
                      type="button"
                      aria-label={`Remove ${label} from series`}
                      title={`Remove ${label} from all pages of this series`}
                      disabled={removeCharacter.isPending}
                      onClick={() => removeCharacter.mutate({ tagId: c.id, label })}
                    >
                      ×
                    </button>
                  </span>
                );
              })}
            </div>
          )}
          <div className="toolbar series-assign-bar">
            <span className="muted">Assign characters:</span>
            <TagInput
              value={seriesChar}
              onChange={setSeriesChar}
              onSubmit={submitSeriesCharacters}
              single
              category="character"
              placeholder="character name (or comma-separated)…"
              ariaLabel="Assign character to series"
            />
            <button
              className="primary"
              disabled={!parseCharacters(seriesChar).length || assignCharacters.isPending}
              onClick={() => submitSeriesCharacters(seriesChar)}
            >
              Assign to all {d.size} {d.size === 1 ? "page" : "pages"}
            </button>
          </div>
        </div>
      )}

      {selecting && (
        <>
          <p className="muted series-hint">
            Click pages to tick them, or drag across a run of pages. Shift-click ticks everything in between. Ctrl+A ticks all, Esc clears.
          </p>
          <PagePicker images={d.images} picked={picked} onPick={setPicked} blurred={(image) => safe.enabled && ratingAbove(image.rating, safe.ceiling)} />
        </>
      )}

      {mode === "read" && (
        <div className="series-pages">
          {d.images.map((image, index) => {
            const hidden = covered(image);
            if (hidden && safe.style === "hide")
              return (
                <p key={image.id} className="series-page-hidden muted" data-testid="series-page">
                  Page {index + 1} is hidden by safe mode.
                </p>
              );
            return (
              <figure className={`series-page${picked.has(image.id) ? " picked" : ""}`} key={image.id} data-testid="series-page">
                <button
                  className="series-page-open"
                  aria-label={hidden ? `Reveal page ${index + 1}` : `Open page ${index + 1}`}
                  onClick={() => (hidden ? setRevealed(new Set([...revealed, image.id])) : onOpen(image.id, ids))}
                >
                  <img
                    src={previewUrl(image.id)}
                    alt={`Page ${index + 1}`}
                    loading="lazy"
                    className={hidden ? "blurred" : ""}
                    style={{ aspectRatio: `${image.width} / ${image.height}` }}
                  />
                  {hidden && <span className="blur-cover big">{image.rating} · click to reveal</span>}
                </button>
                <figcaption>
                  <button
                    className={`check inline${picked.has(image.id) ? " on" : ""}`}
                    role="checkbox"
                    aria-checked={picked.has(image.id)}
                    aria-label={`Select page ${index + 1}`}
                    onMouseDown={noShiftTextSelect}
                    onClick={(event) => pickPage(image.id, event.shiftKey)}
                  >
                    {picked.has(image.id) ? "✓" : ""}
                  </button>
                  <b>
                    {index + 1} / {d.size}
                  </b>
                  <span className="series-page-name" title={image.path ?? undefined}>
                    {fileName(image)}
                  </span>
                  <button className="link danger" disabled={takeOut.isPending} onClick={() => takeOut.mutate([image.id])}>
                    Take out
                  </button>
                </figcaption>
              </figure>
            );
          })}
        </div>
      )}

      {!arranging && (picked.size > 0 || selecting) && (
        <div className="bulk-bar" role="toolbar" aria-label="Page actions">
          <b>{picked.size} selected</b>
          <button className="link" onClick={() => setPicked(new Set(ids))}>
            Select all {ids.length}
          </button>
          {selecting && (
            <button className="link" onClick={() => setPicked(new Set(ids.filter((i) => !picked.has(i))))}>
              Invert
            </button>
          )}
          <button className="link" disabled={!picked.size} onClick={() => setPicked(new Set())}>
            Clear
          </button>
          <span className="sep" />
          <TagInput
            value={pageChar}
            onChange={setPageChar}
            onSubmit={submitPageCharacters}
            single
            category="character"
            placeholder="assign character…"
            ariaLabel="Assign character to selected pages"
          />
          <button
            className="primary"
            disabled={!picked.size || !parseCharacters(pageChar).length || assignCharacters.isPending}
            onClick={() => submitPageCharacters(pageChar)}
          >
            Assign {picked.size}
          </button>
          <span className="sep" />
          <button
            className="secondary"
            disabled={takeOut.isPending || !picked.size}
            onClick={() => takeOut.mutate([...picked], { onSuccess: () => setPicked(new Set()) })}
            title="Take them out of this series; they stay in your library"
          >
            Take out {picked.size}
          </button>
          <FindSourcesButton ids={ids.filter((i) => picked.has(i))} />
          <button className="secondary danger" disabled={!picked.size} onClick={() => setDeleting(ids.filter((i) => picked.has(i)))} title="Delete the files from the NAS">
            🗑 Delete {picked.size}…
          </button>
        </div>
      )}
      {deleting && (
        <DeleteDialog
          ids={deleting}
          onCancel={() => setDeleting(null)}
          onDone={() => {
            setDeleting(null);
            setPicked(new Set());
            void qc.invalidateQueries({ queryKey: key });
          }}
        />
      )}

      {arranging && (
        <>
          <p className="muted series-hint">
            Drag a page onto another to move it there, or use ↑ ↓. ✕ takes a picture out of the series; the board remembers and won&apos;t add it back.
          </p>
          <div className="simple-grid series-arrange">
            {d.images.map((image, index) => {
              const blurred = safe.enabled && ratingAbove(image.rating, safe.ceiling);
              return (
                <div
                  key={image.id}
                  className={`art-card series-card${dragging === image.id ? " dragging" : ""}${over === image.id && dragging !== image.id ? " drop-target" : ""}`}
                  data-testid="series-card"
                  draggable
                  onDragStart={(event) => {
                    setDragging(image.id);
                    event.dataTransfer.effectAllowed = "move";
                    event.dataTransfer.setData("text/plain", String(image.id));
                  }}
                  onDragOver={(event) => {
                    event.preventDefault();
                    if (over !== image.id) setOver(image.id);
                  }}
                  onDragLeave={() => setOver((now) => (now === image.id ? null : now))}
                  onDrop={(event) => {
                    event.preventDefault();
                    const from = Number(event.dataTransfer.getData("text/plain")) || dragging;
                    if (from && from !== image.id) move(from, index);
                    endDrag();
                  }}
                  onDragEnd={endDrag}
                >
                  <button className="char-pic-open" title={image.path ?? `Image ${image.id}`} onClick={() => onOpen(image.id, ids)}>
                    <img loading="lazy" src={thumbUrl(image.id)} alt={`Page ${index + 1}`} draggable={false} className={blurred ? "blurred" : ""} />
                  </button>
                  <span className="series-card-number">{index + 1}</span>
                  <div className="char-pic-actions">
                    <button className="secondary" aria-label={`Move page ${index + 1} up`} disabled={index === 0} onClick={() => move(image.id, index - 1)}>
                      ↑
                    </button>
                    <button
                      className="secondary"
                      aria-label={`Move page ${index + 1} down`}
                      disabled={index === ids.length - 1}
                      onClick={() => move(image.id, index + 1)}
                    >
                      ↓
                    </button>
                    <button
                      className="secondary danger"
                      aria-label={`Take page ${index + 1} out of the series`}
                      title="Not part of this series"
                      disabled={takeOut.isPending}
                      onClick={() => takeOut.mutate([image.id])}
                    >
                      ✕
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </>
      )}

      {d.removed.length > 0 && (
        <details className={`series-removed${mode !== "read" ? " wide" : ""}`}>
          <summary>Taken out ({d.removed.length}): the board won&apos;t add these back</summary>
          <div className="series-removed-row">
            {d.removed.map((image) => {
              const hidden = safe.enabled && ratingAbove(image.rating, safe.ceiling);
              const hideImg = hidden && safe.style === "hide";
              return (
                <div key={image.id} className="series-removed-item">
                  <button onClick={() => onOpen(image.id, [])} title={image.path ?? undefined}>
                    {hideImg ? (
                      <span className="blur-cover">{image.rating}</span>
                    ) : (
                      <img loading="lazy" src={thumbUrl(image.id)} alt={`Picture ${image.id}`} className={hidden ? "blurred" : ""} />
                    )}
                  </button>
                  <button className="link" disabled={putBack.isPending} onClick={() => putBack.mutate([image.id])}>
                    Put back
                  </button>
                </div>
              );
            })}
          </div>
        </details>
      )}
    </section>
  );
}

const LIST_PAGE = 60;

/** Every series (comic pages, multi-page posts), biggest first; each card opens it. */
export function SeriesList() {
  const qc = useQueryClient();
  const notice = useNotice();
  const safe = useSafeMode();
  const [q, setQ] = useState("");
  const debouncedQ = useDebouncedValue(q, 200);
  const [sort, setSort] = useState("pages");
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [deleting, setDeleting] = useState<number[] | null>(null);
  const [bulkChar, setBulkChar] = useState("");
  useEffect(() => setSelected(new Set()), [debouncedQ]);
  const refresh = () => {
    setSelected(new Set());
    for (const k of ["series-list", "series", "image", "search"]) void qc.invalidateQueries({ queryKey: [k] });
  };
  const selectAll = useMutation({
    mutationFn: () => api<{ ids: number[] }>(`/api/series/ids?q=${encodeURIComponent(debouncedQ)}`),
    onSuccess: (r) => setSelected(new Set(r.ids)),
    onError: (e) => notice(e.message),
  });
  const dissolve = useMutation({
    mutationFn: (ids: number[]) => post<{ removed: number }>("/api/series/bulk/dissolve", { series_ids: ids }),
    onSuccess: (r) => {
      notice(`Removed ${r.removed} series. Their pictures stay in your library; the board won't link them again.`);
      refresh();
    },
    onError: (e) => notice(e.message),
  });
  const gather = useMutation({
    mutationFn: (ids: number[]) => post<{ image_ids: number[] }>("/api/series/bulk/images", { series_ids: ids }),
    onSuccess: (r) => (r.image_ids.length ? setDeleting(r.image_ids) : notice("Those series have no pictures left.")),
    onError: (e) => notice(e.message),
  });
  const bulkAssignCharacters = useMutation({
    mutationFn: ({ seriesIds, characters }: { seriesIds: number[]; characters: string[] }) =>
      post<{ applied: number; images: number; series: number; characters: Array<{ id: number; name: string }> }>(
        "/api/series/bulk/characters",
        { series_ids: seriesIds, characters },
      ),
    onSuccess: (r) => {
      setBulkChar("");
      for (const k of ["image", "search", "characters", "character", "tags"]) void qc.invalidateQueries({ queryKey: [k] });
      const names = r.characters.map((c) => pretty(c.name)).join(", ");
      notice(`Assigned ${names} to ${r.images} picture(s) across ${r.series} series.`);
    },
    onError: (e) => notice(e.message),
  });
  const submitBulkCharacters = (raw: string) => {
    const characters = parseCharacters(raw);
    if (characters.length && selected.size) bulkAssignCharacters.mutate({ seriesIds: [...selected], characters });
  };
  const list = useInfiniteQuery({
    queryKey: ["series-list", debouncedQ, sort],
    queryFn: ({ pageParam, signal }) =>
      api<SeriesListPage>(
        `/api/series?limit=${LIST_PAGE}&offset=${pageParam}&sort=${sort}&q=${encodeURIComponent(debouncedQ)}`,
        { signal },
      ),
    initialPageParam: 0,
    getNextPageParam: (page) => (page.offset + page.items.length < page.total ? page.offset + page.items.length : undefined),
  });
  const items = list.data?.pages.flatMap((p) => p.items) ?? [];
  const total = list.data?.pages[0]?.total;
  const pick = useRangeSelect(items.map((s) => s.id), selected, setSelected);
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">SERIES</p>
          <h1>Series</h1>
          <p className="muted">
            Comic pages and multi-page posts the board linked by itself (page numbers in the file names, or download
            sidecars), plus any you made from a selection. New ones are found after each scan that adds pictures.
          </p>
        </div>
      </div>
      <div className="toolbar">
        <input placeholder="Find a series…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Find a series" />
        <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort series">
          <option value="pages">Most pages</option>
          <option value="newest">Newest</option>
          <option value="title">Title</option>
        </select>
        <span className="spacer" />
        <a className="link" href={href("library", undefined, { q: "pages:yes" })}>
          All their pictures in the library ›
        </a>
        <span className="count-pill">{total?.toLocaleString() ?? "…"} series</span>
      </div>
      {!list.isLoading && !items.length && (
        <div className="empty">
          <span>📑</span>
          <h2>{q ? "No series match" : "No series yet"}</h2>
          <p>Pictures named like <code>12345_p0</code>, <code>page 01</code> or with gallery-dl sidecars are linked after a scan.</p>
        </div>
      )}
      <div className="simple-grid series-grid" onMouseDown={noShiftTextSelect}>
        {items.map((s) => {
          const cover = s.cover;
          const hidden = cover && safe.enabled && ratingAbove(cover.rating, safe.ceiling);
          return (
            <div key={s.id} className={`art-card series-card${selected.has(s.id) ? " selected" : ""}`} data-testid="series-card">
              <a
                className="series-card-link"
                href={href("series", String(s.id))}
                title={s.title}
                onClick={(e) => {
                  if (selected.size || e.ctrlKey || e.metaKey || e.shiftKey) {
                    e.preventDefault(); // while selecting, a click ticks instead of opening
                    pick(s.id, e.shiftKey);
                  }
                }}
              >
                {cover && !(hidden && safe.style === "hide") ? (
                  <img loading="lazy" src={thumbUrl(cover.id)} alt="" className={hidden ? "blurred" : ""} />
                ) : (
                  <span className="series-card-blank">📑</span>
                )}
                <span className="series-badge">📑 {s.size}</span>
                <span className="series-card-title">
                  <b>{s.title}</b>
                  <small>
                    {s.size} pages{s.kind === "manual" ? " · made by hand" : ""}
                  </small>
                </span>
              </a>
              <button
                className={`check${selected.has(s.id) ? " on" : ""}`}
                role="checkbox"
                aria-checked={selected.has(s.id)}
                aria-label={`Select series ${s.title}`}
                onClick={(e) => pick(s.id, e.shiftKey)}
              >
                {selected.has(s.id) ? "✓" : ""}
              </button>
            </div>
          );
        })}
      </div>
      {list.hasNextPage && (
        <button className="secondary load-more" disabled={list.isFetchingNextPage} onClick={() => void list.fetchNextPage()}>
          {list.isFetchingNextPage ? "Loading…" : `Show more (${((total ?? 0) - items.length).toLocaleString()} left)`}
        </button>
      )}
      {selected.size > 0 && (
        <div className="bulk-bar" role="toolbar" aria-label="Series actions">
          <b>{selected.size} selected</b>
          <button className="link" onClick={() => setSelected(new Set(items.map((s) => s.id)))}>
            Select all shown
          </button>
          {total !== undefined && total > items.length && (
            <button className="link" disabled={selectAll.isPending} onClick={() => selectAll.mutate()}>
              Select all {total.toLocaleString()}
            </button>
          )}
          <button className="link" onClick={() => setSelected(new Set())}>
            Clear
          </button>
          <span className="sep" />
          <TagInput
            value={bulkChar}
            onChange={setBulkChar}
            onSubmit={submitBulkCharacters}
            single
            category="character"
            placeholder="assign character…"
            ariaLabel="Assign character to selected series"
          />
          <button
            className="primary"
            disabled={!parseCharacters(bulkChar).length || bulkAssignCharacters.isPending}
            onClick={() => submitBulkCharacters(bulkChar)}
          >
            Assign
          </button>
          <span className="sep" />
          <button
            className="secondary"
            disabled={dissolve.isPending}
            title="Only the grouping goes; the pictures stay in your library"
            onClick={() =>
              window.confirm(`Remove ${selected.size} series? Their pictures stay in your library; only the grouping goes.`) &&
              dissolve.mutate([...selected])
            }
          >
            Remove {selected.size} series
          </button>
          <button className="secondary danger" disabled={gather.isPending} onClick={() => gather.mutate([...selected])} title="Delete every picture in them from the NAS">
            🗑 Delete their pictures…
          </button>
        </div>
      )}
      {deleting && (
        <DeleteDialog
          ids={deleting}
          onCancel={() => setDeleting(null)}
          onDone={() => {
            setDeleting(null);
            refresh();
          }}
        />
      )}
    </section>
  );
}

import { useInfiniteQuery } from "@tanstack/react-query";
import { useWindowVirtualizer } from "@tanstack/react-virtual";
import { MouseEvent, useEffect, useMemo, useRef, useState } from "react";
import { api, formatDuration, ImageItem, ratingAbove, SearchPage, thumbUrl } from "../api";
import { noShiftTextSelect, useRangeSelect } from "../rangeSelect";
import { useSafeMode } from "../safe";
import { BulkBar } from "./BulkBar";
import { useSauceReady } from "./SauceNao";

/** Opens the detail view; `findSource` starts a SauceNAO search there right away. */
export type OpenImage = (id: number, ids: number[], opts?: { findSource?: boolean }) => void;

function columnCount(width: number): number {
  if (width < 480) return 2;
  if (width < 760) return 3;
  if (width < 1050) return 4;
  if (width < 1400) return 5;
  if (width < 1800) return 6;
  if (width < 2200) return 7;
  return 8;
}

/** Virtualised, cursor-paginated grid. Only visible rows are in the DOM, so 100k+ is fine. */
export function Gallery({ query, onOpen }: { query: string; onOpen: OpenImage }) {
  const safe = useSafeMode();
  const listRef = useRef<HTMLDivElement>(null);
  const sentinel = useRef<HTMLDivElement>(null);
  const [columns, setColumns] = useState(() => columnCount(window.innerWidth));
  const [selected, setSelected] = useState<Set<number>>(new Set());
  // "Select" mode: plain clicks tick pictures, no Ctrl/Shift needed
  const [selectMode, setSelectMode] = useState(false);
  const sauceReady = useSauceReady();
  const ratingParam = safe.enabled && safe.style === "hide" ? safe.ceiling : "all";

  const search = useInfiniteQuery({
    queryKey: ["search", query, ratingParam],
    queryFn: ({ pageParam, signal }) =>
      api<SearchPage>(
        `/api/search?q=${encodeURIComponent(query)}&limit=90&rating=${ratingParam}${
          pageParam ? `&cursor=${encodeURIComponent(pageParam)}` : ""
        }`,
        { signal },
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor,
  });

  useEffect(() => setSelected(new Set()), [query, ratingParam]);
  useEffect(() => {
    if (!sentinel.current) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting && search.hasNextPage && !search.isFetchingNextPage) void search.fetchNextPage();
      },
      { rootMargin: "1200px" },
    );
    observer.observe(sentinel.current);
    return () => observer.disconnect();
  }, [search.hasNextPage, search.isFetchingNextPage, search.fetchNextPage]);
  useEffect(() => {
    const resize = () => setColumns(columnCount(window.innerWidth));
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);

  const images = useMemo(() => search.data?.pages.flatMap((page) => page.items) ?? [], [search.data]);
  const ids = useMemo(() => images.map((i) => i.id), [images]);
  const rows: ImageItem[][] = useMemo(() => {
    const out: ImageItem[][] = [];
    for (let i = 0; i < images.length; i += columns) out.push(images.slice(i, i + columns));
    return out;
  }, [images, columns]);
  const virtualizer = useWindowVirtualizer({
    count: rows.length,
    estimateSize: () => (columns <= 3 ? 208 : 264),
    overscan: 6,
    scrollMargin: listRef.current?.offsetTop ?? 0,
  });
  const virtualRows = virtualizer.getVirtualItems();
  const first = search.data?.pages[0];
  const selecting = selectMode || selected.size > 0;
  const stopSelecting = () => {
    setSelected(new Set());
    setSelectMode(false);
  };

  // Shift-click ranges run over every loaded result (`ids`), not just the rows in the DOM
  const pick = useRangeSelect(ids, selected, setSelected);

  const click = (event: MouseEvent, image: ImageItem) => {
    const onCheck = (event.target as HTMLElement).closest(".check") !== null;  // the tick circle
    if (event.shiftKey || event.ctrlKey || event.metaKey || selecting || onCheck) {
      pick(image.id, event.shiftKey);
      return;
    }
    onOpen(image.id, ids);
  };

  return (
    <div>
      <div className="results-line">
        <b>{first ? (first.total >= 0 ? `${first.total.toLocaleString()}${first.count_exact === false ? "+" : ""}` : "…") : "—"}</b> works
        {first?.parsed_warnings.map((warning) => (
          <span className="warning" key={warning}>
            {warning}
          </span>
        ))}
        <button
          className={`link select-toggle${selectMode ? " on" : ""}`}
          onClick={() => (selecting ? stopSelecting() : setSelectMode(true))}
          title="Tick pictures with plain clicks"
        >
          {selecting ? "✓ Done selecting" : "☐ Select"}
        </button>
        {selectMode && !selected.size && (
          <span>
            Click pictures to tick them, or{" "}
            <button className="link" onClick={() => setSelected(new Set(ids))}>
              select all {ids.length} loaded
            </button>
          </span>
        )}
        <span className="hint-inline">Ctrl/⌘-click or Shift-click to select</span>
      </div>
      {search.isError && <p className="error">{search.error.message}</p>}
      {!search.isLoading && !images.length && !search.isError && (
        <div className="empty">
          <span>✳</span>
          <h2>{query ? "Nothing matches" : "No art indexed yet"}</h2>
          <p>{query ? "Try fewer terms, or check the warnings above." : "Open Processing and run a scan of your library."}</p>
        </div>
      )}
      <div className="gallery-virtual" ref={listRef} onMouseDown={noShiftTextSelect}>
        <div style={{ height: Math.max(0, (virtualRows[0]?.start ?? 0) - virtualizer.options.scrollMargin) }} />
        {virtualRows.map((virtualRow) => (
          <div
            className="gallery-row"
            style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
            key={virtualRow.key}
            ref={virtualizer.measureElement}
            data-index={virtualRow.index}
          >
            {rows[virtualRow.index].map((image) => {
              const blurred = safe.enabled && safe.style === "blur" && ratingAbove(image.rating, safe.ceiling);
              const isSelected = selected.has(image.id);
              return (
                <div
                  className={`art-card${isSelected ? " selected" : ""}`}
                  key={image.id}
                  title={image.path ?? `Image ${image.id}`}
                  data-testid="art-card"
                >
                  <button
                    type="button"
                    className="art-card-open"
                    onClick={(event) => click(event, image)}
                    title={image.path ?? `Image ${image.id}`}
                  >
                    <img loading="lazy" src={thumbUrl(image.id)} alt="" className={blurred ? "blurred" : ""} />
                    <span className="image-meta">
                      <span>{image.missing ? "⚠ missing" : `#${image.id}`}</span>
                      <span>
                        {image.dup_group ? "⧉ " : ""}
                        {image.person_count ? `👤${image.person_count} ` : ""}
                        {image.favorite ? "★" : ""}
                      </span>
                    </span>
                    {image.series && (
                      <span className="series-badge" title={`${image.series.title} · page ${image.series.position} of ${image.series.size}`}>
                        📑 {image.series.position}/{image.series.size}
                      </span>
                    )}
                    {image.media_kind === "video" && (
                      <span className="video-badge" aria-label="video">
                        ▶ {formatDuration(image.duration_ms)}
                      </span>
                    )}
                    {blurred && <span className="blur-cover">{image.rating}</span>}
                  </button>
                  <button
                    type="button"
                    className={`check${isSelected ? " on" : ""}${selecting ? "" : " hover-only"}`}
                    role="checkbox"
                    aria-checked={isSelected}
                    aria-label={`Select picture ${image.id}`}
                    onClick={(event) => {
                      event.stopPropagation();
                      pick(image.id, event.shiftKey);
                    }}
                  >
                    {isSelected ? "✓" : ""}
                  </button>
                  {sauceReady && !selecting && image.media_kind !== "video" && (
                    <button
                      type="button"
                      className="card-action"
                      aria-label={`Find the source of picture ${image.id}`}
                      title="Find source on SauceNAO"
                      onClick={(event) => {
                        event.stopPropagation();
                        onOpen(image.id, ids, { findSource: true });
                      }}
                    >
                      🔎
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        ))}
        <div style={{ height: Math.max(0, virtualizer.getTotalSize() - ((virtualRows.at(-1)?.end ?? 0) - virtualizer.options.scrollMargin)) }} />
      </div>
      <div ref={sentinel} className="sentinel">
        {search.isFetchingNextPage ? "Loading more…" : search.hasNextPage ? "" : images.length ? "You’re all caught up." : ""}
      </div>
      {selected.size > 0 && (
        <BulkBar
          ids={[...selected]}
          onClear={stopSelecting}
          onSelectAll={() => setSelected(new Set(ids))}
        />
      )}
    </div>
  );
}

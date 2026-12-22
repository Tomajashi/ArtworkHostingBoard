import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { api, post, pretty, TagRow } from "../api";
import { TagInput } from "../components/TagInput";
import { useNotice } from "../notice";
import { href } from "../router";
import { useDebouncedValue } from "../useDebounce";

/** Tag management: rename, merge, aliases, implications, series (spec section 7). */
export function Tags() {
  const [q, setQ] = useState("");
  const debouncedQ = useDebouncedValue(q, 200);
  const [category, setCategory] = useState("");
  const [sort, setSort] = useState("count");
  const [open, setOpen] = useState<number | null>(null);
  const PAGE = 200;
  const tags = useInfiniteQuery({
    queryKey: ["tags", debouncedQ, category, sort],
    queryFn: ({ pageParam, signal }) =>
      api<{ total: number; offset: number; items: TagRow[] }>(
        `/api/tags?limit=${PAGE}&offset=${pageParam}&sort=${sort}&q=${encodeURIComponent(debouncedQ)}${category ? `&category=${category}` : ""}`,
        { signal },
      ),
    initialPageParam: 0,
    getNextPageParam: (last) => {
      const next = (last.offset ?? 0) + last.items.length;
      return next < last.total ? next : undefined;
    },
  });
  const total = tags.data?.pages[0]?.total;
  const items = tags.data?.pages.flatMap((p) => p.items) ?? [];
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">TAGS</p>
          <h1>Tag management</h1>
          <p>Rename, merge duplicates, add aliases (JP/EN names) and implications. Merged tags keep redirecting.</p>
        </div>
      </div>
      <div className="toolbar">
        <input placeholder="Filter tags…" value={q} onChange={(e) => setQ(e.target.value)} />
        <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Category">
          <option value="">all categories</option>
          {["general", "character", "series", "artist", "meta", "custom"].map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort">
          <option value="count">most used</option>
          <option value="name">name</option>
        </select>
        <span className="spacer" />
        <span className="count-pill">{total ?? "…"} tags</span>
      </div>
      <table className="tag-table">
        <thead>
          <tr>
            <th>Tag</th>
            <th>Category</th>
            <th className="num">Images</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {items.map((t) => (
            <Fragment key={t.id}>
              <tr className={open === t.id ? "open" : ""}>
                <td>
                  <a href={href("library", "", { q: ["character", "artist", "series"].includes(t.category) ? `${t.category}:${t.name}` : t.name })}>
                    <i className={`dot cat-${t.category}`} /> {pretty(t.name)}
                  </a>
                </td>
                <td>{t.category}</td>
                <td className="num">{t.confirmed.toLocaleString()}{t.suggested ? ` (+${t.suggested}?)` : ""}</td>
                <td>
                  <button className="link" onClick={() => setOpen(open === t.id ? null : t.id)}>
                    {open === t.id ? "close" : "edit"}
                  </button>
                </td>
              </tr>
              {open === t.id && (
                <tr>
                  <td colSpan={4}>
                    <TagEditor tag={t} onDone={() => setOpen(null)} />
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
      {tags.hasNextPage && (
        <div className="center">
          <button className="secondary" disabled={tags.isFetchingNextPage} onClick={() => void tags.fetchNextPage()}>
            {tags.isFetchingNextPage ? "Loading…" : "Show more tags"}
          </button>
        </div>
      )}
    </section>
  );
}

type TagDetail = TagRow & {
  aliases: Array<{ id: number; alias: string }>;
  implies: Array<{ id: number; name: string; category: string }>;
  series: { id: number; name: string } | null;
};

function TagEditor({ tag, onDone }: { tag: TagRow; onDone: () => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const detail = useQuery({ queryKey: ["tag", tag.id], queryFn: () => api<TagDetail>(`/api/tags/${tag.id}`) });
  const [rename, setRename] = useState("");
  const [alias, setAlias] = useState("");
  const [mergeInto, setMergeInto] = useState("");
  const [implies, setImplies] = useState("");
  const [series, setSeries] = useState("");
  const refresh = () => {
    void qc.invalidateQueries({ queryKey: ["tags"] });
    void qc.invalidateQueries({ queryKey: ["tag", tag.id] });
  };
  const run = useMutation({
    mutationFn: (fn: () => Promise<unknown>) => fn(),
    onSuccess: refresh,
    onError: (e) => notice(e.message),
  });
  const findTag = async (name: string, category?: string) => {
    const r = await api<{ items: TagRow[] }>(`/api/tags?limit=20&q=${encodeURIComponent(name)}${category ? `&category=${category}` : ""}`);
    const canonical = name.trim().toLowerCase().replaceAll(" ", "_");
    const hit = r.items.find((t) => t.name === canonical);
    if (!hit) throw new Error(`No tag named "${name}"${category ? ` in ${category}` : ""}`);
    return hit;
  };
  const d = detail.data;
  return (
    <div className="tag-editor">
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); run.mutate(() => api(`/api/tags/${tag.id}?name=${encodeURIComponent(rename)}`, { method: "PATCH" })); }}>
        <input placeholder={`rename ${tag.name}`} value={rename} onChange={(e) => setRename(e.target.value)} />
        <button className="secondary" disabled={!rename.trim()}>Rename</button>
      </form>
      <form className="inline-form" onSubmit={(e) => { e.preventDefault(); run.mutate(async () => { await post(`/api/tags/${tag.id}/alias`, { alias }); setAlias(""); }); }}>
        <input placeholder="alias (e.g. レム, Rem)" value={alias} onChange={(e) => setAlias(e.target.value)} />
        <button className="secondary" disabled={!alias.trim()}>Add alias</button>
        <span className="muted">{d?.aliases.map((a) => a.alias).join(", ")}</span>
      </form>
      <form
        className="inline-form"
        onSubmit={(e) => {
          e.preventDefault();
          run.mutate(async () => {
            const target = await findTag(mergeInto, tag.category);
            if (!window.confirm(`Merge "${tag.name}" into "${target.name}"? All images move over.`)) return;
            await post("/api/tags/merge", { from_tag: tag.id, into_tag: target.id });
            notice(`Merged into ${target.name}.`);
            onDone();
          });
        }}
      >
        <TagInput value={mergeInto} onChange={setMergeInto} single category={tag.category === "general" ? undefined : tag.category} placeholder="merge into…" />
        <button className="secondary" disabled={!mergeInto.trim()}>Merge</button>
      </form>
      <form
        className="inline-form"
        onSubmit={(e) => {
          e.preventDefault();
          run.mutate(async () => {
            const target = await findTag(implies);
            await post(`/api/tags/${tag.id}/implication`, { tag: tag.id, implies: target.id });
            setImplies("");
          });
        }}
      >
        <TagInput value={implies} onChange={setImplies} single placeholder="implies… (e.g. maid_headdress → maid)" />
        <button className="secondary" disabled={!implies.trim()}>Add implication</button>
        <span className="muted">{d?.implies.map((t) => `→ ${t.name}`).join(", ")}</span>
      </form>
      {tag.category === "character" && (
        <form className="inline-form" onSubmit={(e) => { e.preventDefault(); run.mutate(() => api(`/api/tags/${tag.id}?series=${encodeURIComponent(series)}`, { method: "PATCH" })); }}>
          <TagInput value={series} onChange={setSeries} single category="series" placeholder={d?.series ? `series: ${d.series.name}` : "set series"} />
          <button className="secondary">Set series</button>
        </form>
      )}
    </div>
  );
}

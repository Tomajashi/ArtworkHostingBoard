import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, post, SeriesDetail } from "../api";
import { useNotice } from "../notice";
import { navigate } from "../router";
import { DeleteDialog } from "./DeleteDialog";
import { SelectionSearchDialog, useSauceStatus } from "./SauceNao";
import { TagInput } from "./TagInput";

type Collection = { id: number; name: string; image_count: number };

/** Actions on a grid selection: bulk add/remove tags, favourite, add to a collection, make a series, find sources, delete. */
export function BulkBar({ ids, onClear, onSelectAll }: { ids: number[]; onClear: () => void; onSelectAll: () => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const [tag, setTag] = useState("");
  const [category, setCategory] = useState("general");
  const [deleting, setDeleting] = useState(false);
  const [sourcing, setSourcing] = useState(false);
  const collections = useQuery({ queryKey: ["collections"], queryFn: () => api<Collection[]>("/api/collections") });
  const sauce = useSauceStatus();

  const done = (message: string) => {
    notice(message);
    void qc.invalidateQueries({ queryKey: ["search"] });
    void qc.invalidateQueries({ queryKey: ["image"] });
  };
  const add = useMutation({
    mutationFn: (name: string) =>
      post<{ applied: number }>("/api/bulk/tags", { image_ids: ids, tags: [{ name, category }] }),
    onSuccess: (r) => {
      setTag("");
      done(`Tag added to ${r.applied} image(s).`);
    },
    onError: (e) => notice(e.message),
  });
  const remove = useMutation({
    mutationFn: async (name: string) => {
      const found = await api<{ items: Array<{ id: number; name: string }> }>(
        `/api/tags?q=${encodeURIComponent(name)}&limit=50`,
      );
      const exact = found.items.filter((t) => t.name === name.trim().toLowerCase().replaceAll(" ", "_"));
      if (!exact.length) throw new Error(`No tag named "${name}"`);
      return post<{ removed: number }>("/api/bulk/tags/remove", { image_ids: ids, tag_ids: exact.map((t) => t.id) });
    },
    onSuccess: (r) => {
      setTag("");
      done(`Tag removed from ${r.removed} image(s); it will not be re-applied.`);
    },
    onError: (e) => notice(e.message),
  });
  const favorite = useMutation({
    mutationFn: (value: boolean) => post("/api/bulk/favorite", { image_ids: ids, favorite: value }),
    onSuccess: () => done("Favourites updated."),
  });
  const collect = useMutation({
    mutationFn: async (target: string) => {
      let id = Number(target);
      if (target === "__new") {
        const name = window.prompt("New collection name");
        if (!name) return null;
        id = (await post<{ id: number }>("/api/collections", { name })).id;
      }
      return post<{ added: number }>(`/api/collections/${id}/images`, { image_ids: ids });
    },
    onSuccess: (r) => {
      if (r) done(`Added ${r.added} image(s) to the collection.`);
      void qc.invalidateQueries({ queryKey: ["collections"] });
    },
    onError: (e) => notice(e.message),
  });

  const makeSeries = useMutation({
    mutationFn: () => post<SeriesDetail>("/api/series", { image_ids: ids }),
    onSuccess: (series) => {
      void qc.invalidateQueries({ queryKey: ["image"] });
      notice(`Made a series of ${series.size} pictures. Check the order and fix it if needed.`);
      onClear();
      navigate("series", String(series.id));
    },
    onError: (e) => notice(e.message),
  });

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const tag = (event.target as HTMLElement)?.tagName;
      if (event.key !== "Delete" || ["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
      if (document.querySelector(".modal-backdrop")) return; // the detail view handles its own Del
      setDeleting(true);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="bulk-bar" role="toolbar" aria-label="Selection actions">
      <b>{ids.length} selected</b>
      <button className="link" onClick={onSelectAll}>
        Select loaded
      </button>
      <span className="sep" />
      <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Tag category">
        {["general", "character", "artist", "series", "meta", "custom"].map((c) => (
          <option key={c}>{c}</option>
        ))}
      </select>
      <TagInput value={tag} onChange={setTag} single placeholder="tag name" category={category === "general" ? undefined : category} />
      <button className="primary" disabled={!tag.trim() || add.isPending} onClick={() => add.mutate(tag.trim())}>
        Add tag
      </button>
      <button className="secondary" disabled={!tag.trim() || remove.isPending} onClick={() => remove.mutate(tag.trim())}>
        Remove tag
      </button>
      <span className="sep" />
      <button className="secondary" onClick={() => favorite.mutate(true)}>
        ★ Favourite
      </button>
      <button className="secondary" onClick={() => favorite.mutate(false)}>
        ☆ Unfavourite
      </button>
      <select
        value=""
        onChange={(e) => e.target.value && collect.mutate(e.target.value)}
        aria-label="Add to collection"
      >
        <option value="">Add to collection…</option>
        {collections.data?.map((c) => (
          <option key={c.id} value={c.id}>
            {c.name} ({c.image_count})
          </option>
        ))}
        <option value="__new">+ New collection</option>
      </select>
      <button
        className="secondary"
        disabled={ids.length < 2 || makeSeries.isPending}
        onClick={() => makeSeries.mutate()}
        title="Group the selected pictures as an ordered series (comic pages, a multi-page post)"
      >
        Make series
      </button>
      {sauce.data?.enabled && sauce.data.key_configured && (
        <button className="secondary" onClick={() => setSourcing(true)} title="Look up where the selected pictures were posted (SauceNAO)">
          Find sources…
        </button>
      )}
      <span className="sep" />
      <button className="secondary danger" onClick={() => setDeleting(true)} title="Delete the selected artwork from the NAS (Del)">
        🗑 Delete…
      </button>
      <button className="clear" onClick={onClear} aria-label="Clear selection">
        ✕
      </button>
      {sourcing && <SelectionSearchDialog ids={ids} onCancel={() => setSourcing(false)} onDone={() => setSourcing(false)} />}
      {deleting && (
        <DeleteDialog
          ids={ids}
          onCancel={() => setDeleting(false)}
          onDone={() => {
            setDeleting(false);
            onClear();
          }}
        />
      )}
    </div>
  );
}

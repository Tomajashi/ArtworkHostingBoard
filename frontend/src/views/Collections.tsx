import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, del, ImageItem, ratingAbove, thumbUrl } from "../api";
import { href, searchFor } from "../router";
import { useSafeMode } from "../safe";

type Collection = { id: number; name: string; description: string | null; image_count: number };
type Saved = { id: number; name: string; query: string };

export function Collections({ id, onOpen }: { id: string; onOpen: (id: number, ids: number[]) => void }) {
  const qc = useQueryClient();
  const safe = useSafeMode();
  const collections = useQuery({ queryKey: ["collections"], queryFn: () => api<Collection[]>("/api/collections") });
  const saved = useQuery({ queryKey: ["saved"], queryFn: () => api<Saved[]>("/api/saved-searches") });
  const images = useQuery({
    queryKey: ["collection", id],
    queryFn: () => api<ImageItem[]>(`/api/collections/${id}/images?limit=200`),
    enabled: !!id,
  });
  const removeCollection = useMutation({
    mutationFn: (cid: number) => del(`/api/collections/${cid}`),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["collections"] }),
  });
  const removeSaved = useMutation({
    mutationFn: (sid: number) => del(`/api/saved-searches/${sid}`),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["saved"] }),
  });
  const current = collections.data?.find((c) => String(c.id) === id);
  return (
    <section className="content">
      <div className="section-heading">
        <div>
          <p className="eyebrow">COLLECTIONS</p>
          <h1>{current ? current.name : "Collections & saved searches"}</h1>
          <p>Select images in the library (Ctrl/⌘-click) to add them to a collection.</p>
        </div>
      </div>
      {!id && (
        <div className="two-col">
          <div className="panel">
            <h2>Collections</h2>
            {collections.data?.map((c) => (
              <div key={c.id} className="list-row">
                <a href={href("collections", String(c.id))}>{c.name}</a>
                <span className="muted">{c.image_count}</span>
                <button className="link danger" onClick={() => window.confirm(`Delete collection "${c.name}"? Images are not touched.`) && removeCollection.mutate(c.id)}>
                  delete
                </button>
              </div>
            ))}
            {!collections.data?.length && <p className="muted">None yet.</p>}
          </div>
          <div className="panel">
            <h2>Saved searches</h2>
            {saved.data?.map((s) => (
              <div key={s.id} className="list-row">
                <a href="#" onClick={(e) => { e.preventDefault(); searchFor(s.query); }}>
                  {s.name}
                </a>
                <code className="muted">{s.query}</code>
                <button className="link danger" onClick={() => removeSaved.mutate(s.id)}>
                  delete
                </button>
              </div>
            ))}
            {!saved.data?.length && <p className="muted">Use “Save search” next to the search box.</p>}
          </div>
        </div>
      )}
      {id && (
        <>
          <a className="back" href={href("collections")}>
            ‹ All collections
          </a>
          <div className="simple-grid">
            {(images.data ?? [])
              .filter((img) => !(safe.enabled && safe.style === "hide" && ratingAbove(img.rating, safe.ceiling)))
              .map((img, _idx, visible) => {
                const blurred = safe.enabled && safe.style === "blur" && ratingAbove(img.rating, safe.ceiling);
                return (
                  <button key={img.id} className="art-card" onClick={() => onOpen(img.id, visible.map((i) => i.id))}>
                    <img loading="lazy" src={thumbUrl(img.id)} alt="" className={blurred ? "blurred" : ""} />
                    {blurred && <span className="blur-cover">{img.rating}</span>}
                  </button>
                );
              })}
          </div>
        </>
      )}
    </section>
  );
}

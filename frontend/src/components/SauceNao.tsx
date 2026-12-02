import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, post, pretty } from "../api";
import { useNotice } from "../notice";
import { useModalFocusTrap } from "./Modal";

export type SauceStatus = {
  enabled: boolean;
  key_configured: boolean;
  consented_at: string | null;
  max_rating: string;
  min_similarity: number;
  upload_size: number;
  quota: { short_limit?: number; long_limit?: number; short_remaining?: number; long_remaining?: number; at?: string } | null;
  cooldown: { kind: string; message: string; until: string } | null;
  queued: number;
};

type SelectionPlan = {
  send: number;
  queued: number;
  skipped: { not_allowed: number; searched: number; queued: number; over_limit: number; missing: number };
  already_searched: number;
  searches_left: number | null;
  queued_before: number;
  estimate_seconds: number;
};

export type SauceMatch = {
  index_id: number;
  index: string;
  similarity: number;
  thumbnail: string | null;
  hidden: boolean;
  urls: string[];
  title: string;
  author: string;
  author_url: string | null;
  characters: string;
  material: string;
  source: string;
};

/** A tag a strong match suggests; `booru` false means a display name from another site. */
export type TagOffer = {
  category: "artist" | "character" | "series";
  name: string;
  tag_id: number | null;
  pictures: number;
  booru: boolean;
  from: string;
  similarity: number;
  on_image: boolean;
};

type SauceResult = {
  status: "none" | "ok";
  results: SauceMatch[];
  searched_at: string | null;
  top_similarity: number | null;
  offers: TagOffer[];
};

export const useSauceStatus = () =>
  useQuery({ queryKey: ["saucenao-status"], queryFn: () => api<SauceStatus>("/api/saucenao/status") });

export function quotaText(quota: SauceStatus["quota"]): string | null {
  if (quota?.long_remaining == null || quota.long_limit == null) return null;
  return `${quota.long_remaining} of ${quota.long_limit} searches left today`;
}

export function durationText(seconds: number): string {
  if (seconds < 60) return "under a minute";
  const minutes = Math.round(seconds / 60);
  return minutes < 90 ? `about ${minutes} min` : `about ${Math.round(minutes / 6) / 10} h`;
}

const host = (link: string) => {
  try {
    return new URL(link).hostname.replace(/^www\./, "");
  } catch {
    return link;
  }
};

/** Detail view: find where a picture was posted, via SauceNAO (opt-in, consent asked once). */
/** True when searching is switched on and has a key: the only time search buttons show. */
export function useSauceReady(): boolean {
  const status = useSauceStatus();
  return Boolean(status.data?.enabled && status.data.key_configured);
}

/**
 * Detail view: find where a picture was posted, via SauceNAO (opt-in, consent asked once).
 * Each change of `trigger` (the "Find source" buttons elsewhere) scrolls here and searches,
 * or just shows the cached result when there is one.
 */
export function SourcesPanel({ imageId, trigger = 0 }: { imageId: number; trigger?: number }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const status = useSauceStatus();
  const enabled = status.data?.enabled ?? false;
  const [asking, setAsking] = useState(false);
  const result = useQuery({
    queryKey: ["saucenao", imageId],
    queryFn: () => api<SauceResult>(`/api/images/${imageId}/saucenao`),
    enabled,
  });
  const search = useMutation({
    mutationFn: (refresh: boolean) => post<SauceResult>(`/api/images/${imageId}/saucenao${refresh ? "?refresh=true" : ""}`),
    onSuccess: (r) => {
      qc.setQueryData(["saucenao", imageId], r);
      void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
    },
    onError: (e) => {
      notice(e.message);
      void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
    },
  });
  const addTag = useMutation({
    mutationFn: (offer: TagOffer) => post(`/api/images/${imageId}/tags`, { name: offer.name, category: offer.category }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["saucenao", imageId] });
      void qc.invalidateQueries({ queryKey: ["image", imageId] });
      void qc.invalidateQueries({ queryKey: ["search"] });
    },
    onError: (e) => notice(e.message),
  });
  useEffect(() => setAsking(false), [imageId]);
  const box = useRef<HTMLDivElement>(null);
  const handled = useRef(0);
  const s0 = status.data;
  const ready = Boolean(s0?.enabled && s0.key_configured) && result.isSuccess;
  useEffect(() => {
    if (!trigger || trigger === handled.current || !ready || !s0) return;
    handled.current = trigger;
    box.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    if (result.data?.status === "ok" || search.isPending) return; // already searched: show it
    if (s0.consented_at) search.mutate(false);
    else setAsking(true);
  }, [trigger, ready, s0, result.data, search]);

  const s = status.data;
  if (!s?.enabled) return null;
  const data = result.data;
  const searched = data?.status === "ok";
  const start = (refresh: boolean) => (s.consented_at ? search.mutate(refresh) : setAsking(true));
  const strong = data?.results.filter((m) => m.similarity >= s.min_similarity) ?? [];
  const weak = data?.results.filter((m) => m.similarity < s.min_similarity) ?? [];

  return (
    <div className="strip sources" ref={box}>
      <div className="sources-head">
        <h3>Source (SauceNAO)</h3>
        {s.key_configured && (
          <button className="secondary" disabled={search.isPending || result.isLoading} onClick={() => start(searched)}>
            {search.isPending ? "Searching…" : searched ? "Search again" : "Find source"}
          </button>
        )}
      </div>
      {!s.key_configured && <p className="muted">Add SAUCENAO_API_KEY to .env to search.</p>}
      {searched && !strong.length && (
        <p className="muted">No match at {s.min_similarity}% or more{weak.length ? "." : "; SauceNAO found nothing similar."}</p>
      )}
      {strong.map((m, i) => (
        <SourceMatch key={`s-${i}`} match={m} />
      ))}
      {data?.offers && data.offers.length > 0 && (
        <div className="source-offers" aria-label="Tags from the matches">
          <span className="muted small">Add tags:</span>
          {data.offers.map((o) =>
            o.on_image ? (
              <span key={`${o.category}-${o.name}`} className={`chip offer done cat-${o.category}`} title="Already on this picture">
                ✓ {pretty(o.name)}
              </span>
            ) : (
              <button
                key={`${o.category}-${o.name}`}
                className={`chip offer cat-${o.category}${o.booru ? "" : " unsure"}`}
                disabled={addTag.isPending}
                onClick={() => addTag.mutate(o)}
                title={
                  `From ${o.from} (${o.similarity.toFixed(1)}%). ` +
                  (o.tag_id ? `${o.pictures} picture(s) have this tag.` : "New tag.") +
                  (o.booru ? "" : ` A display name on ${o.from}, not a booru tag: check it before adding.`)
                }
              >
                + {o.category}: {pretty(o.name)}
                {o.tag_id ? "" : " (new)"}
              </button>
            ),
          )}
        </div>
      )}
      {weak.length > 0 && (
        <details className="weak-matches">
          <summary>
            {weak.length} weak match{weak.length === 1 ? "" : "es"} (below {s.min_similarity}%)
          </summary>
          {weak.map((m, i) => (
            <SourceMatch key={`w-${i}`} match={m} weak />
          ))}
        </details>
      )}
      {searched && data.searched_at && (
        <p className="muted small">
          Searched {new Date(data.searched_at).toLocaleString()}
          {quotaText(s.quota) ? ` · ${quotaText(s.quota)}` : ""}
        </p>
      )}
      {asking && (
        <ConsentDialog
          status={s}
          onCancel={() => setAsking(false)}
          onConsented={() => {
            setAsking(false);
            void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
            search.mutate(searched);
          }}
        />
      )}
    </div>
  );
}

function SourceMatch({ match, weak = false }: { match: SauceMatch; weak?: boolean }) {
  const [reveal, setReveal] = useState(false);
  const heading = match.title || match.material || match.index;
  return (
    <div className={`source-match${weak ? " weak" : ""}`}>
      {match.thumbnail ? (
        <img
          src={match.thumbnail}
          alt=""
          loading="lazy"
          referrerPolicy="no-referrer"
          className={match.hidden && !reveal ? "blurred" : ""}
          onClick={() => setReveal(true)}
          title={match.hidden && !reveal ? "Marked explicit by SauceNAO: click to show" : undefined}
        />
      ) : (
        <span className="source-thumb-missing" />
      )}
      <div>
        <p className="source-title">
          <b>{match.similarity.toFixed(1)}%</b> {heading}
        </p>
        <p className="muted small">
          {match.index}
          {match.author && (
            <>
              {" · "}
              {match.author_url ? (
                <a href={match.author_url} target="_blank" rel="noreferrer noopener">
                  {match.author}
                </a>
              ) : (
                match.author
              )}
            </>
          )}
        </p>
        {(match.characters || (match.material && match.material !== heading)) && (
          <p className="muted small">{[match.characters, match.material !== heading ? match.material : ""].filter(Boolean).join(" · ")}</p>
        )}
        {match.urls.length > 0 && (
          <p className="source-links">
            {match.urls.map((link) => (
              <a key={link} href={link} target="_blank" rel="noreferrer noopener">
                {host(link)}
              </a>
            ))}
          </p>
        )}
      </div>
    </div>
  );
}

/** "Find sources…" for any selection bar; shows only while searching is switched on. */
export function FindSourcesButton({ ids }: { ids: number[] }) {
  const ready = useSauceReady();
  const [open, setOpen] = useState(false);
  if (!ready) return null;
  return (
    <>
      <button
        className="secondary"
        disabled={!ids.length}
        onClick={() => setOpen(true)}
        title="Look up where the selected pictures were posted (SauceNAO)"
      >
        🔎 Find sources…
      </button>
      {open && <SelectionSearchDialog ids={ids} onCancel={() => setOpen(false)} onDone={() => setOpen(false)} />}
    </>
  );
}

/** Selection bar: queue a SauceNAO search for each selected picture, confirmed every time. */
export function SelectionSearchDialog({ ids, onDone, onCancel }: { ids: number[]; onDone: () => void; onCancel: () => void }) {
  const qc = useQueryClient();
  const notice = useNotice();
  const status = useSauceStatus();
  const [refresh, setRefresh] = useState(false);
  const [understood, setUnderstood] = useState(false);
  const plan = useQuery({
    queryKey: ["saucenao-plan", ids, refresh],
    queryFn: () => post<SelectionPlan>("/api/bulk/saucenao", { image_ids: ids, refresh, confirm: false }),
    staleTime: 0,
  });
  const send = useMutation({
    mutationFn: () => post<SelectionPlan>("/api/bulk/saucenao", { image_ids: ids, refresh, confirm: true }),
    onSuccess: (r) => {
      void qc.invalidateQueries({ queryKey: ["saucenao-status"] });
      notice(
        r.queued
          ? `Queued ${r.queued} SauceNAO search${r.queued === 1 ? "" : "es"} (${durationText(r.estimate_seconds)}). ` +
              "Results show in each picture's detail view; search source:found to list the matches."
          : "Nothing was queued.",
      );
      onDone();
    },
    onError: (e) => notice(e.message),
  });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (["Escape", "Delete"].includes(event.key)) event.stopPropagation();
      if (event.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onCancel]);

  const p = plan.data;
  const s = status.data;
  const count = p?.send ?? 0;
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef);
  const pictures = (n: number) => `${n} picture${n === 1 ? "" : "s"}`;
  const skipped = p
    ? [
        p.skipped.searched && `${p.skipped.searched} searched before`,
        p.skipped.queued && `${p.skipped.queued} already queued`,
        p.skipped.not_allowed && `${p.skipped.not_allowed} not allowed (rated above “${s?.max_rating ?? "sensitive"}”, not tagged yet, or a video)`,
        p.skipped.over_limit && `${p.skipped.over_limit} over today's limit`,
        p.skipped.missing && `${p.skipped.missing} gone`,
      ].filter(Boolean)
    : [];
  // portalled to <body>: the bulk bar's transform would otherwise trap this fixed overlay
  return createPortal(
    <div
      className="modal-backdrop delete-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <section className="delete-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-label="Find sources on SauceNAO">
        <h2>{p ? `Send ${pictures(count)} to SauceNAO?` : "Find sources on SauceNAO"}</h2>
        {plan.isError && <p className="warning-box">{plan.error.message}</p>}
        {p && (
          <>
            <p>
              The board uploads each picture's {s?.upload_size ?? 256} px thumbnail to <b>saucenao.com</b>, an outside service, one
              after another within SauceNAO's limits. The originals never leave the NAS.
            </p>
            <ul className="muted consent-points">
              {count > 0 && (
                <li>
                  Takes {durationText(p.estimate_seconds)}
                  {p.queued_before ? `, after the ${p.queued_before} searches already queued` : ""}. You can close the board meanwhile.
                </li>
              )}
              <li>
                {p.searches_left == null ? "A free account allows 100 searches a day." : `${p.searches_left} searches left today.`}
              </li>
              {skipped.length > 0 && <li>Skipped: {skipped.join(", ")}.</li>}
            </ul>
            {p.already_searched > 0 && (
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={refresh}
                  onChange={(e) => {
                    setRefresh(e.target.checked);
                    setUnderstood(false); // the count changes: confirm it again
                  }}
                />{" "}
                Search the{" "}
                {pictures(p.already_searched)} searched before again
              </label>
            )}
            {count > 0 && (
              <label className="check-row">
                <input type="checkbox" checked={understood} onChange={(e) => setUnderstood(e.target.checked)} /> I understand these{" "}
                {pictures(count)} will be sent to saucenao.com
              </label>
            )}
          </>
        )}
        <div className="button-row">
          <button className="primary" disabled={!understood || !count || send.isPending || plan.isFetching} onClick={() => send.mutate()}>
            {send.isPending ? "Queuing…" : `Send ${count} to SauceNAO`}
          </button>
          <button className="secondary" onClick={onCancel} autoFocus>
            Cancel
          </button>
        </div>
      </section>
    </div>,
    document.body,
  );
}

/** Asked once, before the first upload: what is sent where. */
function ConsentDialog({ status, onConsented, onCancel }: { status: SauceStatus; onConsented: () => void; onCancel: () => void }) {
  const notice = useNotice();
  const agree = useMutation({
    mutationFn: () => post("/api/saucenao/consent"),
    onSuccess: onConsented,
    onError: (e) => notice(e.message),
  });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      // keep the detail view behind the dialog from reacting
      if (["Escape", "Delete", "ArrowLeft", "ArrowRight"].includes(event.key)) event.stopPropagation();
      if (event.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onCancel]);
  const limit = status.quota?.long_limit;
  const dialogRef = useRef<HTMLElement>(null);
  useModalFocusTrap(dialogRef);
  return createPortal(
    <div
      className="modal-backdrop delete-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <section className="delete-dialog" ref={dialogRef} role="dialog" aria-modal="true" aria-label="Send pictures to SauceNAO">
        <h2>Send pictures to SauceNAO?</h2>
        <p>
          To find where a picture was posted, the board uploads its {status.upload_size} px thumbnail to <b>saucenao.com</b>, an outside
          service. The original file never leaves the NAS.
        </p>
        <ul className="muted consent-points">
          <li>SauceNAO says it deletes uploaded pictures within about half an hour.</li>
          <li>Pictures rated above “{status.max_rating}” are never sent.</li>
          <li>Each search counts against your SauceNAO account{limit ? ` (${limit} a day)` : ""}.</li>
          <li>You're asked once. Switch the feature off any time in Settings → Reverse search.</li>
        </ul>
        <div className="button-row">
          <button className="primary" disabled={agree.isPending} onClick={() => agree.mutate()}>
            {agree.isPending ? "Saving…" : "Send and search"}
          </button>
          <button className="secondary" onClick={onCancel} autoFocus>
            Cancel
          </button>
        </div>
      </section>
    </div>,
    document.body,
  );
}

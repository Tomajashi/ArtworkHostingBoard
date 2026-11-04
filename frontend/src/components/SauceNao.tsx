import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { api, post } from "../api";
import { useNotice } from "../notice";

export type SauceStatus = {
  enabled: boolean;
  key_configured: boolean;
  consented_at: string | null;
  max_rating: string;
  min_similarity: number;
  upload_size: number;
  quota: { short_limit?: number; long_limit?: number; short_remaining?: number; long_remaining?: number; at?: string } | null;
  cooldown: { kind: string; message: string; until: string } | null;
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

type SauceResult = { status: "none" | "ok"; results: SauceMatch[]; searched_at: string | null; top_similarity: number | null };

export const useSauceStatus = () =>
  useQuery({ queryKey: ["saucenao-status"], queryFn: () => api<SauceStatus>("/api/saucenao/status") });

export function quotaText(quota: SauceStatus["quota"]): string | null {
  if (quota?.long_remaining == null || quota.long_limit == null) return null;
  return `${quota.long_remaining} of ${quota.long_limit} searches left today`;
}

const host = (link: string) => {
  try {
    return new URL(link).hostname.replace(/^www\./, "");
  } catch {
    return link;
  }
};

/** Detail view: find where a picture was posted, via SauceNAO (opt-in, consent asked once). */
export function SourcesPanel({ imageId }: { imageId: number }) {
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
  useEffect(() => setAsking(false), [imageId]);

  const s = status.data;
  if (!s?.enabled) return null;
  const data = result.data;
  const searched = data?.status === "ok";
  const start = (refresh: boolean) => (s.consented_at ? search.mutate(refresh) : setAsking(true));
  const strong = data?.results.filter((m) => m.similarity >= s.min_similarity) ?? [];
  const weak = data?.results.filter((m) => m.similarity < s.min_similarity) ?? [];

  return (
    <div className="strip sources">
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
  return createPortal(
    <div
      className="modal-backdrop delete-backdrop"
      onClick={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <section className="delete-dialog" role="dialog" aria-modal="true" aria-label="Send pictures to SauceNAO">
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

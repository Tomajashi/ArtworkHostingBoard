import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { api, LibraryBrief, LibraryState } from "../api";
import { href } from "../router";

const time = (iso: string | null | undefined) => (iso ? new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : null);

/** A slim line under the header while the pictures can't be reached (NAS off, not set up). */
export function LibraryBanner({ initial }: { initial?: LibraryBrief }) {
  const status = useQuery({
    queryKey: ["library-status"],
    queryFn: () => api<{ state: LibraryState; worker: string | null }>("/api/library/status"),
    refetchInterval: 30_000,
    retry: false,
  });
  const live = status.data?.state;
  const state = live?.state ?? initial?.state;
  if (!state || state === "online") return null;
  const since = time(live?.since ?? initial?.since);
  return (
    <div className={`library-banner ${state}`} aria-live="polite" data-testid="library-banner">
      {state === "offline" && (
        <span>
          <b>NAS offline{since ? ` since ${since}` : ""}.</b> Retrying in the background; thumbnails and settings still work.
          {live?.error && <span className="muted"> ({live.error})</span>}
        </span>
      )}
      {state === "connecting" && <span>Connecting to the NAS…</span>}
      {state === "unconfigured" && <span>The board doesn&apos;t know where your pictures are yet.</span>}
      <a href={href("settings")}>Library settings</a>
    </div>
  );
}

/** Shown instead of the app when the server doesn't answer at all (it keeps retrying). */
export function Unreachable({ message, retrying, onRetry }: { message: string; retrying: boolean; onRetry: () => void }) {
  useEffect(() => {
    const timer = window.setInterval(onRetry, 15_000);
    return () => window.clearInterval(timer);
  }, [onRetry]);
  return (
    <main className="unreachable" data-testid="unreachable">
      <span className="brand-mark">A</span>
      <h1>Can&apos;t reach your board</h1>
      <p className="muted">
        The server at <code>{window.location.host || "this address"}</code> isn&apos;t answering. It may be starting up, or the machine it runs on is
        off. This page tries again every 15 seconds.
      </p>
      <p className="muted small">{message}</p>
      <button className="primary" onClick={onRetry} disabled={retrying}>
        {retrying ? "Trying…" : "Try again"}
      </button>
    </main>
  );
}

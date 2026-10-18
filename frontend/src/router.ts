import { useEffect, useState } from "react";

// Tiny hash router: #/library?q=rem, #/characters/inbox, #/character/12, #/image/5 ...
// Hash routing needs no server rewrites, so it works behind any reverse-proxy sub-path.

export type Route = { view: string; sub: string; params: URLSearchParams };

export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  const [view = "library", sub = ""] = path.split("/");
  return { view: view || "library", sub, params: new URLSearchParams(query) };
}

export function href(view: string, sub = "", params?: Record<string, string | undefined>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) if (v) qs.set(k, v);
  const query = qs.toString();
  return `#/${view}${sub ? `/${sub}` : ""}${query ? `?${query}` : ""}`;
}

export function navigate(view: string, sub = "", params?: Record<string, string | undefined>) {
  window.location.hash = href(view, sub, params);
}

export function searchFor(query: string) {
  navigate("library", "", { q: query });
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

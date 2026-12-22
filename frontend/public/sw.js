/* Artwork Board service worker: lets the installed app open when the server can't be reached.
 *
 *   navigations to the app (./ or index.html)  network first, then the cached shell
 *   assets/* (hashed build files)              cache first: a name never changes content
 *   everything else (api, thumbs, full files)  not touched: the browser fetches it as usual
 *
 * main.tsx registers it as sw.js?v=<build>, so each build installs a new worker with its own
 * caches, and activating it deletes the previous build's caches.
 */

const BUILD = new URL(self.location.href).searchParams.get("v") || "dev";
const PREFIX = "artwork-board-";
const SHELL_CACHE = `${PREFIX}shell-v1-${BUILD}`;
const ASSET_CACHE = `${PREFIX}assets-v1-${BUILD}`;
// A phone on the wrong Wi-Fi can wait ~20 s for a NAS that isn't there; open the cached shell sooner.
const NAVIGATION_TIMEOUT_MS = 4000;
// Library content and the API always come from the server, never from a cache.
const NETWORK_ONLY = /^(api|thumbs|crops|files|docs|healthz)(\/|$)/;

const scopeUrl = (path = "") => new URL(path, self.registration.scope).href;

/** The request's path inside the scope ("" for the app itself), or null outside it. */
function inScope(url) {
  const base = new URL(self.registration.scope).pathname;
  return url.pathname.startsWith(base) ? url.pathname.slice(base.length) : null;
}

const isHtml = (response) => (response.headers.get("content-type") || "").includes("text/html");
const usableShell = (response) => response.ok && !response.redirected && isHtml(response);
const usableAsset = (response) =>
  response.ok && !response.redirected && response.type === "basic" && !isHtml(response);

/** Cache a fresh copy of index.html under both of its names, plus the build files it loads. */
async function storeShell(response) {
  const html = await response.clone().text();
  const shell = await caches.open(SHELL_CACHE);
  await shell.put(scopeUrl(), response.clone());
  await shell.put(scopeUrl("index.html"), response);

  const assets = await caches.open(ASSET_CACHE);
  const urls = new Set();
  for (const match of html.matchAll(/(?:src|href)="(?:\.?\/)?(assets\/[^"?#]+)"/g)) urls.add(scopeUrl(match[1]));
  await Promise.all(
    [...urls].map(async (url) => {
      if (await assets.match(url)) return;
      try {
        const asset = await fetch(url);
        if (usableAsset(asset)) await assets.put(url, asset);
      } catch {
        // offline halfway through: the page fetches it again and the asset route caches it
      }
    }),
  );
}

self.addEventListener("install", (event) => {
  self.skipWaiting();
  event.waitUntil(
    (async () => {
      try {
        const response = await fetch(scopeUrl(), { cache: "no-cache" });
        if (usableShell(response)) await storeShell(response);
      } catch {
        // offline or behind a login redirect: the next successful app load fills the cache instead
      }
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const current = new Set([SHELL_CACHE, ASSET_CACHE]);
      const names = await caches.keys();
      await Promise.all(names.filter((n) => n.startsWith(PREFIX) && !current.has(n)).map((n) => caches.delete(n)));
      await self.clients.claim();
    })(),
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  const path = inScope(url);
  if (path === null || NETWORK_ONLY.test(path)) return;

  if (request.mode === "navigate") {
    if (path === "" || path === "index.html") appShell(event);
    return;
  }
  if (path.startsWith("assets/") || path.startsWith("icons/") || path === "manifest.webmanifest") {
    event.respondWith(cacheFirst(event));
  }
});

/** Network first, so a reachable server always serves the current build; the cached shell otherwise. */
function appShell(event) {
  const network = fetch(event.request);
  const cacheFill = network
    .then((response) => (usableShell(response) ? storeShell(response.clone()) : undefined))
    .catch(() => {});
  event.waitUntil(cacheFill);
  event.respondWith(
    (async () => {
      let timer;
      try {
        const response = await Promise.race([
          network,
          new Promise((_, reject) => {
            timer = setTimeout(() => reject(new Error("timeout")), NAVIGATION_TIMEOUT_MS);
          }),
        ]);
        clearTimeout(timer);
        // a reverse proxy answers 502/504 while the board itself is down
        if (response.status < 500) return response;
      } catch {
        clearTimeout(timer);
        // offline, unknown host, refused, or too slow
      }
      const cache = await caches.open(SHELL_CACHE);
      const cached = (await cache.match(scopeUrl())) || (await cache.match(scopeUrl("index.html")));
      return cached || network; // nothing cached yet: let the browser show its own error page
    })(),
  );
}

async function cacheFirst(event) {
  const cache = await caches.open(ASSET_CACHE);
  const hit = await cache.match(event.request, { ignoreVary: true });
  if (hit) return hit;
  const response = await fetch(event.request);
  if (usableAsset(response)) event.waitUntil(cache.put(event.request, response.clone()));
  return response;
}

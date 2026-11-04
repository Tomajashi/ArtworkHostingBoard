/// <reference types="vite/client" />
import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "./App";
import { listenForInstallPrompt } from "./components/InstallApp";
import "./style.css";
import "./pwa.css";

// Before rendering: Chrome offers installing once per page load, possibly before any page shows the button.
listenForInstallPrompt();

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, staleTime: 10_000 } },
});

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </React.StrictMode>,
);

// Offline shell (public/sw.js), production builds only: under `npm run dev` it would cache Vite's modules.
// Registered per build (sw.js?v=index-<hash>), so each build installs a new worker with fresh caches.
// Relative URL and scope, so it also works under a reverse-proxy sub-path.
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  const build = new URL(import.meta.url).pathname.split("/").pop()?.replace(/\.js$/, "") || "dev";
  const register = () =>
    navigator.serviceWorker
      .register(`./sw.js?v=${encodeURIComponent(build)}`, { scope: "./" })
      .catch((error) => console.warn("Offline support unavailable:", error));
  if (document.readyState === "complete") void register();
  else window.addEventListener("load", () => void register(), { once: true });
}

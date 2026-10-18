import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";

// `npm run dev` proxies the API to a backend on :8000 (uvicorn or `docker compose up`).
const backend = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  // relative asset URLs: the same build works at / and under a proxy sub-path
  base: "./",
  server: {
    proxy: {
      "/api": backend,
      "/thumbs": backend,
      "/healthz": backend,
    },
  },
  build: {
    outDir: fileURLToPath(new URL("../backend/static", import.meta.url)),
    emptyOutDir: true,
  },
});

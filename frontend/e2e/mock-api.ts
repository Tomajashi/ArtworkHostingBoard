import type { Page, Route } from "@playwright/test";

// A tiny in-memory backend: just enough state for the inbox and search flows.
const PIXEL =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

type Cluster = {
  id: number;
  size: number;
  image_count: number;
  state: string;
  cohesion: number;
  suggested_name: string | null;
  suggested_score: number;
  review_needed: number;
  named_tag_id: number | null;
  named_tag: string | null;
  samples: Array<{ detection_id: number; image_id: number }>;
  sample_image_ids: number[];
};

export type MockState = {
  clusters: Cluster[];
  characterImages: Record<string, number[]>;
  calls: Array<{ method: string; path: string; body: unknown }>;
};

function image(id: number) {
  return {
    id,
    path: `/library/art/${id}.png`,
    width: 800,
    height: 1200,
    rating: "general",
    favorite: false,
    person_count: 1,
    dup_group: null,
    missing: false,
    size_bytes: 1000,
    format: "png",
  };
}

export async function mockApi(page: Page): Promise<MockState> {
  const state: MockState = {
    clusters: [
      {
        id: 1, size: 6, image_count: 5, state: "new", cohesion: 0.9, suggested_name: "rem_(re:zero)",
        suggested_score: 1, review_needed: 0, named_tag_id: null, named_tag: null,
        samples: [1, 2, 3].map((i) => ({ detection_id: i, image_id: i })), sample_image_ids: [1, 2, 3],
      },
      {
        id: 2, size: 4, image_count: 4, state: "new", cohesion: 0.8, suggested_name: null,
        suggested_score: 0, review_needed: 0, named_tag_id: null, named_tag: null,
        samples: [4, 5].map((i) => ({ detection_id: i, image_id: i })), sample_image_ids: [4, 5],
      },
    ],
    characterImages: {},
    calls: [],
  };
  const json = (route: Route, body: unknown, status = 200) =>
    route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/thumbs/**", (route) =>
    route.fulfill({ status: 200, contentType: "image/png", body: Buffer.from(PIXEL, "base64") }),
  );
  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    // the board may be served under a sub-path (https://nas/artwork/api/...)
    const path = url.pathname.replace(/^.*?(?=\/api\/)/, "");
    let body: unknown = null;
    try {
      body = req.postDataJSON();
    } catch {
      body = null;
    }
    state.calls.push({ method: req.method(), path: path + url.search, body });

    if (path === "/api/config")
      return json(route, {
        version: "test", auth_mode: "none", needs_setup: false, safe_mode_default: false,
        safe_rating_ceiling: "sensitive", safe_mode_style: "hide", thumb_size: 256, preview_size: 1280,
        inbox_min_size: 3, sorts: ["newest"], tag_categories: [],
      });
    if (path === "/api/inbox/stats")
      return json(route, {
        suggested: 0, unclustered: 0, characters: Object.keys(state.characterImages).length,
        clusters_new: state.clusters.filter((c) => c.state === "new").length,
      });
    if (path === "/api/clusters" && req.method() === "GET") {
      const wanted = url.searchParams.get("state");
      const items = state.clusters.filter((c) => wanted === "all" || c.state === wanted);
      return json(route, { total: items.length, min_size: 3, items });
    }
    const name = path.match(/^\/api\/clusters\/(\d+)\/name$/);
    if (name) {
      const cluster = state.clusters.find((c) => c.id === Number(name[1]))!;
      const tag = String((body as { name: string }).name).toLowerCase().replaceAll(" ", "_");
      cluster.state = "named";
      cluster.named_tag = tag;
      state.characterImages[tag] = cluster.sample_image_ids;
      return json(route, { cluster, tag: { id: 99, name: tag }, confirmed: cluster.size, assign_job: 1 });
    }
    const merge = path.match(/^\/api\/clusters\/(\d+)\/merge$/);
    if (merge) {
      const source = state.clusters.find((c) => c.id === Number(merge[1]))!;
      const target = state.clusters.find((c) => c.id === Number(url.searchParams.get("into")))!;
      state.clusters = state.clusters.filter((c) => c !== source);
      target.size += source.size;
      if (target.named_tag) state.characterImages[target.named_tag].push(...source.sample_image_ids);
      return json(route, { target });
    }
    if (path === "/api/autocomplete") {
      const q = (url.searchParams.get("q") ?? "").replace(/^\w+:/, "");
      const all = [
        { name: "rem_(re:zero)", category: "character", usage: 42, prefix: "character:" },
        { name: "red_hair", category: "general", usage: 900, prefix: "" },
        ...Object.keys(state.characterImages).map((n) => ({ name: n, category: "character", usage: 5, prefix: "character:" })),
      ];
      return json(route, all.filter((s) => s.name.startsWith(q)));
    }
    if (path === "/api/search") {
      const q = url.searchParams.get("q") ?? "";
      const m = q.match(/character:(\S+)/);
      const ids = m ? state.characterImages[m[1]] ?? [] : [1, 2, 3, 4, 5, 6];
      return json(route, { items: ids.map(image), total: ids.length, next_cursor: null, parsed_warnings: [], seed: null, limit: 90 });
    }
    if (path === "/api/saucenao/status")
      return json(route, {
        enabled: false, key_configured: false, consented_at: null, max_rating: "sensitive", min_similarity: 80,
        upload_size: 256, quota: null, cooldown: null, queued: 0,
      });
    if (path === "/api/saved-searches") return json(route, []);
    if (path === "/api/collections") return json(route, []);
    if (path === "/api/delete/jobs") // queued deletes: the worker is done with all of them
      return json(route, {
        jobs: (url.searchParams.get("ids") ?? "").split(",").filter(Boolean).map((id) => ({ id: Number(id), status: "done", finished: true, error: null, result: { errors: [] } })),
      });
    return json(route, { detail: `unmocked ${path}` }, 404);
  });
  return state;
}

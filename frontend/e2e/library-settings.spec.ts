import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const current = {
  source: "smb", url: "smb://192.168.1.20/media/art/anime", mounted_at: "/library", library_mode: "rw",
  readable: true, writable: true, nas_host: "192.168.1.20", smb_share: "media/art/anime", smb_version: "3.0",
  smb_username: "artuser", nfs_export: "", nfs_version: "4.1", library_host_path: "",
};
const base = {
  current, pending: null, changes: {}, apply: { windows: "powershell -ExecutionPolicy Bypass -File scripts\\set-library.ps1", linux: "sh scripts/set-library.sh" },
  smb_versions: ["2.1", "3.0", "3.1.1"], nfs_versions: ["4.1"], scan_folders: [] as string[],
  client_root: "\\\\192.168.1.20\\media\\art\\anime", client_root_is_default: true, base_path: "",
};
const tree: Record<string, string[]> = { "": ["pixiv", "twitter"], pixiv: ["2023", "2024"] };

async function libraryApi(page: Page, state: MockState) {
  let page_ = { ...base };
  await page.route(/\/api\/library\/location/, async (route) => {
    const req = route.request();
    if (req.method() === "PUT") {
      const body = req.postDataJSON();
      state.calls.push({ method: "PUT", path: "/api/library/location", body });
      page_ = {
        ...page_, pending: { ...current, ...body },
        changes: { nas_host: ["192.168.1.20", body.nas_host], smb_share: ["media/art/anime", body.smb_share] },
      } as typeof page_;
    }
    if (req.method() === "DELETE") page_ = { ...page_, pending: null, changes: {} };
    return route.fulfill({ contentType: "application/json", body: JSON.stringify(page_) });
  });
  await page.route("**/api/library/folders**", (route) => {
    const under = new URL(route.request().url()).searchParams.get("under") ?? "";
    const folders = (tree[under] ?? []).map((name) => ({ name, path: under ? `${under}/${name}` : name, included: false }));
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ under, parent: null, folders, truncated: false }) });
  });
  await page.route("**/api/settings", (route) => {
    if (route.request().method() === "GET")
      return route.fulfill({ contentType: "application/json", body: JSON.stringify({ values: {}, overrides: {}, defaults: {}, schema: [] }) });
    state.calls.push({ method: route.request().method(), path: "/api/settings", body: route.request().postDataJSON() });
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ applied: {}, rejected: {}, jobs: { scan: 1 } }) });
  });
}

test("change the NAS share: saved as pending with the command to apply it", async ({ page }) => {
  const state = await mockApi(page);
  await libraryApi(page, state);
  await page.goto("/#/settings");
  const panel = page.getByTestId("library-panel");
  await expect(panel).toContainText("smb://192.168.1.20/media/art/anime");
  await expect(panel).toContainText("read-write");

  await panel.getByRole("button", { name: "Change location…" }).click();
  await panel.getByLabel("NAS address").fill("nas.local");
  await panel.getByLabel("Share and folder").fill("art/manga");
  await panel.getByRole("button", { name: "Save change" }).click();

  expect(state.calls.find((c) => c.path === "/api/library/location")?.body).toMatchObject({
    source: "smb", nas_host: "nas.local", smb_share: "art/manga", smb_version: "3.0", smb_username: "artuser",
  });
  const pending = page.getByTestId("pending-location");
  await expect(pending).toContainText("Pending change, not applied yet");
  await expect(pending).toContainText("nas.local");
  await expect(pending).toContainText("scripts\\set-library.ps1");
  await expect(pending).toContainText("sh scripts/set-library.sh");
  await pending.getByRole("button", { name: "Discard pending change" }).click();
  await expect(pending).toBeHidden();
});

test("choose folders to index with the folder picker", async ({ page }) => {
  const state = await mockApi(page);
  await libraryApi(page, state);
  await page.goto("/#/settings");
  const panel = page.getByTestId("library-panel");
  await expect(panel.getByTestId("chosen-folders")).toContainText("Whole library");
  await panel.getByLabel("twitter", { exact: true }).check();
  await panel.getByRole("button", { name: "Open pixiv" }).click();
  await panel.getByLabel("2024", { exact: true }).check();
  await expect(panel.getByTestId("chosen-folders")).toContainText("twitter");
  await expect(panel.getByTestId("chosen-folders")).toContainText("pixiv/2024");
  await panel.getByRole("button", { name: "Save folders" }).click();
  await expect(page.getByRole("status")).toContainText("Indexing 2 folder(s)");
  const call = state.calls.find((c) => c.path === "/api/settings" && c.method === "PUT");
  expect(call?.body).toEqual({ values: { scan_folders: "twitter\npixiv/2024" } });
});

test("set the library path on my PC", async ({ page }) => {
  const state = await mockApi(page);
  await libraryApi(page, state);
  await page.goto("/#/settings");
  const input = page.getByLabel("Library path on my PC");
  await expect(input).toHaveAttribute("placeholder", /\\\\192.168.1.20\\media\\art\\anime/);
  await input.fill("X:\\Art\\anime");
  await expect(page.getByTestId("library-panel")).toContainText("X:\\Art\\anime\\folder\\art.png");
  await page.getByTestId("library-panel").getByRole("button", { name: "Save", exact: true }).click();
  const call = state.calls.find((c) => c.path === "/api/settings" && c.method === "PUT");
  expect(call?.body).toEqual({ values: { library_client_path: "X:\\Art\\anime" } });
});

test("the detail view shows where the file is on my PC", async ({ page }) => {
  await mockApi(page);
  await page.route(/\/api\/images\/\d+\?/, (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        id: 1, path: "/library/pixiv/a.png", width: 800, height: 1200, rating: "general", favorite: false, person_count: 0,
        dup_group: null, missing: false, size_bytes: 1000, format: "png", tags: {}, suggested_tags: {}, detections: [],
        collections: [], similar: [], versions: [], exif: {}, tag_model: null, detect_model: null,
        paths: [{ path: "/library/pixiv/a.png", client_path: "X:\\Art\\pixiv\\a.png", flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
      }),
    }),
  );
  await page.goto("/#/library");
  await page.locator(".art-card").first().click();
  await expect(page.getByRole("dialog", { name: "Image 1" })).toContainText("On your PC: X:\\Art\\pixiv\\a.png");
  await page.getByRole("button", { name: "Copy" }).click();
  await expect(page.getByRole("status")).toContainText("Path copied.");
});

test("the board works under a sub-path behind a reverse proxy", async ({ page }) => {
  const state = await mockApi(page);
  // a proxy that serves the built board at /artwork/ (assets fetched from the preview server)
  await page.route(/\/artwork\/(?!api\/|thumbs\/)/, async (route) => {
    const response = await route.fetch({ url: route.request().url().replace("/artwork/", "/") });
    await route.fulfill({ response });
  });
  const requested: string[] = [];
  page.on("request", (r) => requested.push(new URL(r.url()).pathname));
  await page.goto("/artwork/#/library");
  await expect(page.locator(".art-card")).toHaveCount(6);
  expect(state.calls.some((c) => c.path.startsWith("/api/search"))).toBeTruthy();
  const server = requested.filter((p) => /\/(api|thumbs|assets)\//.test(p));
  expect(server.length).toBeGreaterThan(0);
  expect(server.filter((p) => !p.startsWith("/artwork/"))).toEqual([]);  // nothing escapes the prefix
});

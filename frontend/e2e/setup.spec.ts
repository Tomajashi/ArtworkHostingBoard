import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const CONFIG = {
  version: "test", auth_mode: "none", needs_setup: false, safe_mode_default: false, safe_rating_ceiling: "sensitive",
  safe_mode_style: "hide", thumb_size: 256, preview_size: 1280, inbox_min_size: 3, sorts: ["newest"], tag_categories: [],
};
const ONLINE = { state: "online", managed: true, kind: "smb", source: "smb://nas.local/art", since: "2026-11-04T12:00:00+00:00", error: null };
const OFFLINE = { ...ONLINE, state: "offline", error: "can't reach nas.local: is the NAS on, and is the address right?", retry_in: 40 };
const SETUP = {
  managed: true, config: null, state: { state: "unconfigured", managed: true, since: null, error: null }, worker: null,
  needs_setup: true, host_folders: true, mounted_at: "/library", smb_versions: ["2.1", "3.0", "3.1.1"], nfs_versions: ["3", "4.1"],
};
const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
const tree: Record<string, string[]> = { "": ["tank", "backup"], tank: ["art", "media"], "tank/art": [] };

/** A fresh, managed install: the setup screen shows until a location is saved or put off. */
async function freshInstall(page: Page, state: MockState, setup: object = SETUP) {
  let configured = false;
  const log = (path: string, body: unknown) => state.calls.push({ method: "POST", path, body });
  await page.route("**/api/config", (route) =>
    route.fulfill(json({ ...CONFIG, library: { state: configured ? "online" : "unconfigured", managed: true, since: null, needs_setup: !configured } })),
  );
  await page.route("**/api/library/setup", (route) => {
    if (route.request().method() === "GET") return route.fulfill(json(setup));
    log("/api/library/setup", route.request().postDataJSON());
    configured = true;
    const config = route.request().postDataJSON().config;
    return route.fulfill(json({ ...setup, config: { ...config, url: "smb://nas.local/art" }, state: ONLINE, needs_setup: false }));
  });
  await page.route("**/api/library/setup/later", (route) => {
    log("/api/library/setup/later", null);
    configured = true;
    return route.fulfill(json({ ...setup, needs_setup: false }));
  });
  await page.route("**/api/library/test", (route) => {
    const body = route.request().postDataJSON();
    log("/api/library/test", body);
    if (body.config.host === "wrong.local") return route.fulfill(json({ ok: false, error: "can't find a machine called wrong.local; check the NAS address" }));
    return route.fulfill(json({ ok: true, error: null, sample: ["2023/", "2024/", "cover.png"], count: 3 }));
  });
  await page.route("**/api/library/host-folders**", (route) => {
    const under = new URL(route.request().url()).searchParams.get("under") ?? "";
    const parent = under.includes("/") ? under.slice(0, under.lastIndexOf("/")) : under ? "." : null;
    return route.fulfill(json({ under, parent, path: under ? `/host/${under}` : "/host", folders: tree[under] ?? [] }));
  });
  await page.route("**/api/scan**", (route) => {
    log("/api/scan", null);
    return route.fulfill(json({ queued: true }));
  });
}

const posts = (state: MockState, path: string) => state.calls.filter((c) => c.path === path).map((c) => c.body);

test("first run: choose an SMB share, test it, save, start the first scan", async ({ page }) => {
  const state = await mockApi(page);
  await freshInstall(page, state);
  await page.goto("/");
  const screen = page.getByTestId("setup-screen");
  await expect(screen.getByRole("heading", { name: "Where are your pictures?" })).toBeVisible();

  await screen.getByRole("radio", { name: /SMB share/ }).click();
  await screen.getByLabel("NAS address").fill("wrong.local");
  await screen.getByLabel("Share (and folder)").fill("art");
  await screen.getByRole("button", { name: "Test" }).click();
  await expect(screen.getByRole("alert")).toContainText("can't find a machine called wrong.local");

  await screen.getByLabel("NAS address").fill("nas.local");
  await screen.getByLabel("User name").fill("reader");
  await screen.getByLabel("Password").fill("pw");
  await screen.getByLabel("SMB version").selectOption("3.1.1");
  await screen.getByRole("button", { name: "Test" }).click();
  await expect(screen.getByTestId("test-result")).toContainText("✓ Connected · 3 items in the top folder");
  await expect(screen.getByTestId("test-result")).toContainText("2023/ · 2024/ · cover.png");
  expect(posts(state, "/api/library/test").at(-1)).toEqual({
    config: { kind: "smb", mode: "ro", host: "nas.local", share: "art", username: "reader", version: "3.1.1" },
    password: "pw",
  });

  await screen.getByRole("button", { name: "Save and connect" }).click();
  await expect(screen.getByTestId("library-state")).toContainText("Library online");
  await expect(screen).toContainText("Connected to smb://nas.local/art");
  expect(posts(state, "/api/library/setup")).toHaveLength(1);
  await screen.getByRole("button", { name: "Start the first scan" }).click();
  await expect(page).toHaveURL(/#\/processing$/); // the scan's progress
  await expect(screen).toBeHidden();
  expect(posts(state, "/api/scan")).toHaveLength(1);
});

test("first run: pick a folder on the server with the folder browser", async ({ page }) => {
  const state = await mockApi(page);
  await freshInstall(page, state);
  await page.goto("/");
  const screen = page.getByTestId("setup-screen");
  await screen.getByRole("radio", { name: /Folder on this server/ }).click();
  await expect(screen.getByRole("button", { name: "Save and connect" })).toBeDisabled(); // pick a folder first
  const picker = screen.getByTestId("host-picker");
  await picker.getByRole("button", { name: "📁 tank" }).click();
  await picker.getByRole("button", { name: "📁 art" }).click();
  await expect(picker).toContainText("/host/tank/art");
  await picker.getByRole("button", { name: "Use this folder" }).click();
  await expect(picker.getByRole("button", { name: "✓ Using this folder" })).toBeVisible();
  await screen.getByRole("button", { name: "Save and connect" }).click();
  await expect(screen.getByTestId("library-state")).toContainText("Library online");
  expect(posts(state, "/api/library/setup")[0]).toEqual({ config: { kind: "folder", mode: "ro", folder: "tank/art" }, password: null });
});

test("first run can be put off; without SYS_ADMIN only the Docker folder can be chosen", async ({ page }) => {
  const state = await mockApi(page);
  await freshInstall(page, state, { ...SETUP, managed: false, host_folders: false });
  await page.goto("/");
  const screen = page.getByTestId("setup-screen");
  await expect(screen.getByRole("radio", { name: /SMB share/ })).toBeDisabled();
  await expect(screen.getByRole("radio", { name: /Already mounted by Docker/ })).toHaveAttribute("aria-checked", "true");
  await expect(screen).toContainText("SYS_ADMIN");
  await screen.getByRole("button", { name: "Set up later" }).click();
  await expect(page.getByRole("heading", { name: "Find the right frame." })).toBeVisible();
  expect(posts(state, "/api/library/setup/later")).toHaveLength(1);
});

test("a banner says when the NAS is offline, and links to the library settings", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/config", (route) =>
    route.fulfill(json({ ...CONFIG, library: { state: "offline", managed: true, since: OFFLINE.since, needs_setup: false } })),
  );
  await page.route("**/api/library/status", (route) => route.fulfill(json({ state: OFFLINE, worker: "offline" })));
  await page.goto("/");
  const banner = page.getByTestId("library-banner");
  await expect(banner).toContainText("NAS offline since");
  await expect(banner).toContainText("thumbnails and settings still work");
  await expect(banner).toContainText("can't reach nas.local");
  await banner.getByRole("link", { name: "Library settings" }).click();
  await expect(page).toHaveURL(/#\/settings$/);
});

test("no banner while the library is online", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/config", (route) => route.fulfill(json({ ...CONFIG, library: { state: "online", managed: true, since: null, needs_setup: false } })));
  await page.route("**/api/library/status", (route) => route.fulfill(json({ state: ONLINE, worker: "online" })));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Find the right frame." })).toBeVisible();
  await expect(page.getByTestId("library-banner")).toHaveCount(0);
});

test("when the server doesn't answer, say so and get in once it is back", async ({ page }) => {
  await mockApi(page);
  let up = false;
  await page.route("**/api/config", (route) => (up ? route.fulfill(json(CONFIG)) : route.abort("connectionrefused")));
  await page.goto("/");
  const screen = page.getByTestId("unreachable");
  await expect(screen.getByRole("heading", { name: "Can't reach your board" })).toBeVisible({ timeout: 15_000 });
  up = true;
  await screen.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("heading", { name: "Find the right frame." })).toBeVisible();
});

test("Settings → Library shows the live state and changes the share in place", async ({ page }) => {
  const state = await mockApi(page);
  const setup = { ...SETUP, needs_setup: false, state: OFFLINE, worker: "offline",
    config: { kind: "smb", mode: "ro", host: "nas.local", share: "art", username: "reader", version: "3.0", url: "smb://nas.local/art", has_password: true } };
  await page.route(/\/api\/library\/location$/, (route) =>
    route.fulfill(json({
      setup, current: { source: "bind", url: "/library", mounted_at: "/library", library_mode: "ro", readable: false, writable: false,
        nas_host: "", smb_share: "", smb_version: "3.0", smb_username: "", nfs_export: "", nfs_version: "4.1", library_host_path: "" },
      pending: null, changes: {}, apply: { windows: "", linux: "" }, smb_versions: ["3.0"], nfs_versions: ["4.1"], scan_folders: [],
      client_root: "", client_root_is_default: true, base_path: "",
    })),
  );
  await page.route("**/api/library/folders**", (route) => route.fulfill(json({ under: "", parent: null, folders: [], truncated: false })));
  await page.route("**/api/settings", (route) => route.fulfill(json({ values: {}, overrides: {}, defaults: {}, schema: [] })));
  await page.route("**/api/library/setup", (route) => {
    state.calls.push({ method: "PUT", path: "/api/library/setup", body: route.request().postDataJSON() });
    return route.fulfill(json({ ...setup, state: ONLINE }));
  });
  await page.goto("/#/settings");
  const section = page.getByTestId("managed-location");
  await expect(section.getByTestId("library-state")).toContainText("Library offline");
  await expect(section.getByTestId("library-state")).toContainText("can't reach nas.local");
  await expect(section).toContainText("smb://nas.local/art");
  await section.getByRole("button", { name: "Change location…" }).click();
  await expect(section.getByLabel("Password")).toHaveAttribute("placeholder", "unchanged");
  await section.getByLabel("Share (and folder)").fill("art/anime");
  await section.getByRole("button", { name: "Save and connect" }).click();
  await expect(page.getByRole("status")).toContainText("Connected. Run a scan");
  // the empty password field keeps the stored password
  expect(posts(state, "/api/library/setup")[0]).toMatchObject({ config: { share: "art/anime" }, password: null });
});

import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const item = (id: number) => ({
  id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png",
});

const MATCHES = [
  {
    index_id: 9, index: "Danbooru", similarity: 93.5, thumbnail: null, hidden: false,
    urls: ["https://danbooru.donmai.us/posts/1", "https://www.pixiv.net/artworks/2"], title: "", author: "artist a",
    author_url: null, characters: "rem (re:zero)", material: "re:zero", source: "",
  },
  {
    index_id: 39, index: "ArtStation", similarity: 61.9, thumbnail: null, hidden: false,
    urls: ["https://www.artstation.com/artwork/x"], title: "unrelated", author: "someone",
    author_url: "https://www.artstation.com/someone", characters: "", material: "", source: "",
  },
];

type Sauce = { enabled: boolean; consented: boolean; searched: boolean; refuse?: string };

/** A six-image library plus a stateful SauceNAO backend. */
async function setup(page: Page, state: MockState, sauce: Sauce) {
  await page.route("**/api/search?**", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ items: [1, 2, 3, 4, 5, 6].map(item), total: 6, next_cursor: null, parsed_warnings: [], seed: null, limit: 90 }),
    }),
  );
  await page.route(/\/api\/images\/\d+\?/, (route) => {
    const id = Number(new URL(route.request().url()).pathname.split("/").pop());
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        ...item(id), tags: {}, suggested_tags: {}, detections: [], collections: [], similar: [], versions: [], exif: {},
        paths: [{ path: `/library/art/${id}.png`, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
        tag_model: "wd", detect_model: null,
      }),
    });
  });
  await page.route("**/api/saucenao/status", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        enabled: sauce.enabled, key_configured: true, consented_at: sauce.consented ? "2026-11-04T10:00:00Z" : null,
        max_rating: "sensitive", min_similarity: 80, upload_size: 256, cooldown: null, queued: 0,
        quota: sauce.searched ? { short_limit: 4, long_limit: 100, short_remaining: 3, long_remaining: 99, at: "2026-11-04T10:01:00Z" } : null,
      }),
    }),
  );
  await page.route("**/api/saucenao/consent", (route) => {
    state.calls.push({ method: "POST", path: "/api/saucenao/consent", body: null });
    sauce.consented = true;
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ consented_at: "2026-11-04T10:00:00Z" }) });
  });
  await page.route(/\/api\/images\/\d+\/saucenao/, (route) => {
    const req = route.request();
    const url = new URL(req.url());
    state.calls.push({ method: req.method(), path: url.pathname.replace(/^.*?(?=\/api\/)/, "") + url.search, body: null });
    const found = { status: "ok", results: MATCHES, searched_at: "2026-11-04T10:01:00Z", top_similarity: 93.5 };
    if (req.method() === "POST") {
      if (sauce.refuse)
        return route.fulfill({ status: 403, contentType: "application/json", body: JSON.stringify({ detail: sauce.refuse, kind: "not_allowed" }) });
      sauce.searched = true;
      return route.fulfill({ contentType: "application/json", body: JSON.stringify(found) });
    }
    const none = { status: "none", results: [], searched_at: null, top_similarity: null };
    return route.fulfill({ contentType: "application/json", body: JSON.stringify(sauce.searched ? found : none) });
  });
}

async function openThird(page: Page) {
  await page.goto("/#/library");
  await page.locator(".art-card").nth(2).click();
  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible();
}

test("find a picture's source from the detail view; consent is asked once", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: false, searched: false });
  await openThird(page);

  const panel = page.locator(".sources");
  await expect(panel.getByRole("heading", { name: "Source (SauceNAO)" })).toBeVisible();
  await panel.getByRole("button", { name: "Find source" }).click();

  const consent = page.getByRole("dialog", { name: "Send pictures to SauceNAO" });
  await expect(consent).toContainText("256 px thumbnail");
  await expect(consent).toContainText("rated above “sensitive” are never sent");
  await consent.getByRole("button", { name: "Send and search" }).click();
  await expect(consent).toBeHidden();
  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible(); // the detail view stays open

  await expect(panel).toContainText("93.5% re:zero");
  await expect(panel).toContainText("Danbooru · artist a");
  await expect(panel).toContainText("rem (re:zero)");
  await expect(panel.getByRole("link", { name: "danbooru.donmai.us" })).toHaveAttribute("href", "https://danbooru.donmai.us/posts/1");
  await expect(panel.getByRole("link", { name: "pixiv.net" })).toBeVisible();
  await expect(panel.locator("summary")).toHaveText("1 weak match (below 80%)");
  await expect(panel.getByText("unrelated")).toBeHidden(); // weak matches start folded
  await expect(panel).toContainText("99 of 100 searches left today");
  expect(state.calls.filter((c) => c.method === "POST").map((c) => c.path)).toEqual(["/api/saucenao/consent", "/api/images/3/saucenao"]);

  // consent is remembered: searching again goes straight to SauceNAO
  await panel.getByRole("button", { name: "Search again" }).click();
  await expect.poll(() => state.calls.filter((c) => c.method === "POST").length).toBe(3);
  expect(state.calls.at(-1)?.path).toBe("/api/images/3/saucenao?refresh=true");
  await expect(page.getByRole("dialog", { name: "Send pictures to SauceNAO" })).toBeHidden();
});

test("a strong match offers its tags; one click adds one to the picture", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: true, searched: true });
  const added = new Set<string>();
  const offer = (category: string, name: string, extra: Record<string, unknown>) => ({
    category, name, tag_id: null, pictures: 0, booru: true, from: "Danbooru", similarity: 93.5,
    on_image: added.has(`${category}:${name}`), ...extra,
  });
  await page.route(/\/api\/images\/\d+\/saucenao/, (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok", results: MATCHES, searched_at: "2026-11-04T10:01:00Z", top_similarity: 93.5,
        offers: [
          offer("artist", "artist_a", { tag_id: 5, pictures: 12 }),
          offer("artist", "someone", { booru: false, from: "pixiv", similarity: 85 }),
          offer("character", "rem_(re:zero)", { tag_id: 7, pictures: 40, on_image: true }),
          offer("series", "re:zero_kara_hajimeru_isekai_seikatsu", {}),
        ],
      }),
    }),
  );
  await page.route(/\/api\/images\/\d+\/tags$/, (route) => {
    const body = route.request().postDataJSON() as { name: string; category: string };
    state.calls.push({ method: "POST", path: new URL(route.request().url()).pathname, body });
    added.add(`${body.category}:${body.name}`);
    return route.fulfill({ status: 201, contentType: "application/json", body: JSON.stringify({ image_id: 3, tag_id: 5, name: body.name }) });
  });
  await openThird(page);

  const offers = page.getByLabel("Tags from the matches");
  await expect(offers.getByRole("button", { name: "+ artist: artist a" })).toBeVisible();
  await expect(offers.getByText("✓ rem (re:zero)")).toBeVisible(); // already on the picture: nothing to add
  await expect(offers.getByRole("button", { name: "+ series: re:zero kara hajimeru isekai seikatsu (new)" })).toBeVisible();
  const unsure = offers.getByRole("button", { name: "+ artist: someone (new)" });
  await expect(unsure).toHaveClass(/unsure/); // a pixiv display name, not a booru tag
  await expect(unsure).toHaveAttribute("title", /not a booru tag/);

  await offers.getByRole("button", { name: "+ artist: artist a" }).click();
  await expect(offers.getByText("✓ artist a")).toBeVisible();
  expect(state.calls.find((c) => c.path === "/api/images/3/tags")?.body).toEqual({ name: "artist_a", category: "artist" });
  expect(state.calls.filter((c) => c.path === "/api/images/3/tags")).toHaveLength(1); // nothing else was added
});

test("the 🔎 on a grid card opens the picture and searches it right away", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: true, searched: false });
  await page.goto("/#/library");
  const card = page.locator(".art-card").nth(2);
  await card.hover();
  await card.getByRole("button", { name: "Find the source of picture 3" }).click();

  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible();
  await expect(page.locator(".sources")).toContainText("93.5% re:zero");
  expect(state.calls.filter((c) => c.method === "POST").map((c) => c.path)).toEqual(["/api/images/3/saucenao"]);
});

test("🔎 Find source at the top of the detail view asks consent once, then shows the result", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: false, searched: false });
  await openThird(page);
  const detail = page.getByRole("dialog", { name: "Image 3" });
  await detail.getByRole("button", { name: "🔎 Find source", exact: true }).click();

  const consent = page.getByRole("dialog", { name: "Send pictures to SauceNAO" });
  await consent.getByRole("button", { name: "Send and search" }).click();
  await expect(page.locator(".sources")).toContainText("93.5% re:zero");

  // already searched: the button only brings the result into view, it does not search again
  await detail.getByRole("button", { name: "🔎 Find source", exact: true }).click();
  await expect(page.locator(".sources")).toBeInViewport();
  expect(state.calls.filter((c) => c.method === "POST").map((c) => c.path)).toEqual([
    "/api/saucenao/consent",
    "/api/images/3/saucenao",
  ]);
});

test("cards and the detail view show no 🔎 while SauceNAO is switched off", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: false, consented: false, searched: false });
  await page.goto("/#/library");
  await page.locator(".art-card").nth(2).hover();
  await expect(page.getByRole("button", { name: /Find the source/ })).toHaveCount(0);
  await page.locator(".art-card").nth(2).click();
  await expect(page.getByRole("dialog", { name: "Image 3" })).toContainText("Original");
  await expect(page.getByRole("button", { name: /Find source/ })).toHaveCount(0);
});

test("cancelling the consent dialog sends nothing", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: false, searched: false });
  await openThird(page);
  await page.locator(".sources").getByRole("button", { name: "Find source" }).click();
  const consent = page.getByRole("dialog", { name: "Send pictures to SauceNAO" });
  await page.keyboard.press("Escape");
  await expect(consent).toBeHidden();
  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible(); // Escape closed only the dialog
  expect(state.calls.filter((c) => c.method === "POST")).toEqual([]);
});

test("a refused search shows the board's reason", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, {
    enabled: true, consented: true, searched: false,
    refuse: "This picture is rated explicit; only pictures rated up to sensitive are sent to SauceNAO.",
  });
  await openThird(page);
  await page.locator(".sources").getByRole("button", { name: "Find source" }).click();
  await expect(page.getByRole("status")).toContainText("This picture is rated explicit");
});

test("find sources for a selection: preview what is sent, confirm, queue", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: true, consented: true, searched: false });
  await page.route("**/api/bulk/saucenao", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; refresh: boolean; confirm: boolean };
    state.calls.push({ method: "POST", path: "/api/bulk/saucenao", body });
    const send = body.refresh ? 3 : 2;
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        send, queued: body.confirm ? send : 0, already_searched: 1, searches_left: 99, queued_before: 0,
        estimate_seconds: 30,
        skipped: { searched: body.refresh ? 0 : 1, not_allowed: 1, queued: 0, over_limit: 0, missing: 0 },
      }),
    });
  });
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  for (const n of [0, 1, 2, 3]) await cards.nth(n).click({ modifiers: ["Control"] });
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  await expect(bar).toContainText("4 selected");
  await bar.getByRole("button", { name: "Find sources…" }).click();

  const dialog = page.getByRole("dialog", { name: "Find sources on SauceNAO" });
  await expect(dialog.getByRole("heading")).toHaveText("Send 2 pictures to SauceNAO?");
  await expect(dialog).toContainText("256 px thumbnail");
  await expect(dialog).toContainText("Takes under a minute");
  await expect(dialog).toContainText("99 searches left today");
  await expect(dialog).toContainText("Skipped: 1 searched before, 1 not allowed");
  const sendButton = dialog.getByRole("button", { name: /^Send \d+ to SauceNAO$/ });
  await expect(sendButton).toBeDisabled(); // not until the upload is acknowledged
  await dialog.getByRole("checkbox", { name: /I understand these 2 pictures/ }).check();
  await expect(sendButton).toBeEnabled();

  // including the picture searched before changes the count, so it is confirmed again
  await dialog.getByRole("checkbox", { name: /searched before again/ }).check();
  await expect(dialog.getByRole("heading")).toHaveText("Send 3 pictures to SauceNAO?");
  await expect(sendButton).toBeDisabled();
  await dialog.getByRole("checkbox", { name: /I understand these 3 pictures/ }).check();
  await sendButton.click();

  await expect(page.getByRole("status")).toContainText("Queued 3 SauceNAO searches");
  await expect(dialog).toBeHidden();
  const confirmed = state.calls.filter((c) => c.path === "/api/bulk/saucenao").at(-1)?.body as {
    image_ids: number[];
    refresh: boolean;
    confirm: boolean;
  };
  expect([...confirmed.image_ids].sort()).toEqual([1, 2, 3, 4]);
  expect(confirmed).toMatchObject({ refresh: true, confirm: true });
  expect(state.calls.filter((c) => c.path === "/api/bulk/saucenao" && (c.body as { confirm: boolean }).confirm)).toHaveLength(1);
});

test("the selection bar offers no SauceNAO search while it is switched off", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: false, consented: false, searched: false });
  await page.goto("/#/library");
  await page.locator(".art-card").nth(0).click({ modifiers: ["Control"] });
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  await expect(bar).toContainText("1 selected");
  await expect(bar.getByRole("button", { name: "Find sources…" })).toHaveCount(0);
});

test("nothing about SauceNAO shows while it is switched off", async ({ page }) => {
  const state = await mockApi(page);
  await setup(page, state, { enabled: false, consented: false, searched: false });
  await openThird(page);
  await expect(page.getByRole("dialog", { name: "Image 3" })).toContainText("Original");
  await expect(page.locator(".sources")).toHaveCount(0);
  expect(state.calls.some((c) => c.path.includes("/saucenao") && c.path.startsWith("/api/images"))).toBe(false);
});

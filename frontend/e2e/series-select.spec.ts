import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const SAUCE_ON = {
  enabled: true, key_configured: true, consented_at: null, max_rating: "sensitive", min_similarity: 80,
  upload_size: 256, quota: null, cooldown: null, queued: 0,
};

const item = (id: number) => ({
  id, path: `/library/comic/page_${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png", series: null,
});
const ON = { enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null };

/** Three series (two on the first page of the list), series 5 has pages 3, 1, 2. */
async function shelf(page: Page, state: MockState, pictures: Record<number, number[]> = { 5: [3, 1, 2], 9: [7, 8], 12: [20, 21] }) {
  const all = [
    { id: 5, title: "Chapter one", kind: "auto", size: 3, cover: item(3) },
    { id: 9, title: "Holiday post", kind: "manual", size: 2, cover: item(7) },
    { id: 12, title: "Sketches", kind: "auto", size: 2, cover: item(20) },
  ];
  const json = (body: unknown) => ({ contentType: "application/json", body: JSON.stringify(body) });
  const log = (path: string, body: unknown) => state.calls.push({ method: "POST", path, body });
  await page.route(/\/api\/series\?/, (route) => {
    const offset = Number(new URL(route.request().url()).searchParams.get("offset") ?? 0);
    return route.fulfill(json({ total: all.length, offset, items: offset === 0 ? all.slice(0, 2) : all.slice(2) }));
  });
  await page.route(/\/api\/series\/ids/, (route) => route.fulfill(json({ ids: all.map((s) => s.id) })));
  await page.route(/\/api\/series\/bulk\/(dissolve|images)$/, (route) => {
    const body = route.request().postDataJSON() as { series_ids: number[] };
    const path = new URL(route.request().url()).pathname;
    log(path, body);
    return path.endsWith("dissolve")
      ? route.fulfill(json({ removed: body.series_ids.length }))
      : route.fulfill(json({ image_ids: body.series_ids.flatMap((id) => pictures[id] ?? []) }));
  });
  await page.route(/\/api\/series\/5(\/images\/remove)?$/, (route) => {
    const path = new URL(route.request().url()).pathname;
    let pages = [3, 1, 2];
    if (path.endsWith("/remove")) {
      const body = route.request().postDataJSON() as { image_ids: number[] };
      log(path, body);
      pages = pages.filter((p) => !body.image_ids.includes(p));
    }
    return route.fulfill(json({ id: 5, title: "Chapter one", kind: "auto", custom_order: false, size: pages.length, images: pages.map(item), removed: [] }));
  });
  await page.route("**/api/delete/status", (route) => route.fulfill(json(ON)));
  await page.route("**/api/images/delete", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[] };
    log("/api/images/delete", body);
    const n = body.image_ids.length;
    return route.fulfill(json({ requested: n, trashed_files: n, trashed_images: n, deleted_files: 0, removed_images: 0, errors: [] }));
  });
}

const posts = (state: MockState, path: string) => state.calls.filter((c) => c.path.endsWith(path)).map((c) => c.body);

test("tick series, select all of them, and remove the grouping", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  page.on("dialog", (dialog) => void dialog.accept());
  await page.goto("/#/series");
  const cards = page.getByTestId("series-card");
  await expect(cards).toHaveCount(2);

  await page.getByRole("checkbox", { name: "Select series Chapter one" }).click();
  const bar = page.getByRole("toolbar", { name: "Series actions" });
  await expect(bar).toContainText("1 selected");
  await cards.nth(1).locator(".series-card-link").click(); // while selecting, a click ticks
  await expect(page).toHaveURL(/#\/series$/);
  await expect(bar).toContainText("2 selected");
  await bar.getByRole("button", { name: "Select all 3" }).click();
  await expect(bar).toContainText("3 selected");

  await bar.getByRole("button", { name: "Remove 3 series" }).click();
  await expect(page.getByRole("status")).toContainText("Removed 3 series. Their pictures stay in your library");
  expect(posts(state, "/api/series/bulk/dissolve")).toEqual([{ series_ids: [5, 9, 12] }]);
  await expect(bar).toBeHidden();
});

test("delete every picture of the ticked series through the delete dialog", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.goto("/#/series");
  await page.getByRole("checkbox", { name: "Select series Chapter one" }).click();
  await page.getByRole("checkbox", { name: "Select series Holiday post" }).click();
  await page.getByRole("toolbar", { name: "Series actions" }).getByRole("button", { name: "🗑 Delete their pictures…" }).click();

  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Delete 5 artworks?");
  await dialog.getByRole("button", { name: "Move 5 to trash" }).click();
  await expect(page.getByRole("status")).toContainText("Moved 5 artwork(s) to the NAS trash");
  expect(posts(state, "/api/series/bulk/images")).toEqual([{ series_ids: [5, 9] }]);
  expect(posts(state, "/api/images/delete")).toEqual([{ image_ids: [3, 1, 2, 7, 8], permanent: false, confirm: false }]);
});

test("more than 5000 pictures are deleted in batches the server accepts", async ({ page }) => {
  const state = await mockApi(page);
  const many = Array.from({ length: 6001 }, (_, i) => 100000 + i);
  await shelf(page, state, { 5: many });
  await page.goto("/#/series");
  await page.getByRole("checkbox", { name: "Select series Chapter one" }).click();
  await page.getByRole("toolbar", { name: "Series actions" }).getByRole("button", { name: "🗑 Delete their pictures…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await dialog.getByRole("button", { name: "Move 6001 to trash" }).click();
  await expect(page.getByRole("status")).toContainText("Moved 6001 artwork(s) to the NAS trash");
  expect(posts(state, "/api/images/delete").map((b) => (b as { image_ids: number[] }).image_ids.length)).toEqual([5000, 1001]);
});

test("on a series page, tick pages to take them out or delete them; select all", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.goto("/#/series/5");
  await expect(page.getByTestId("series-page")).toHaveCount(3);

  await page.getByRole("checkbox", { name: "Select page 1" }).click();
  await page.getByRole("checkbox", { name: "Select page 3" }).click();
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  await expect(bar).toContainText("2 selected");
  await bar.getByRole("button", { name: "Take out 2" }).click();
  await expect(page.getByRole("status")).toContainText("Taken out of the series");
  expect(posts(state, "/api/series/5/images/remove")).toEqual([{ image_ids: [3, 2] }]);
  await expect(page.getByTestId("series-page")).toHaveCount(1);

  await page.getByRole("checkbox", { name: "Select page 1" }).click();
  await bar.getByRole("button", { name: /Select all/ }).click();
  await bar.getByRole("button", { name: /🗑 Delete/ }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toBeVisible();
  await dialog.getByRole("button", { name: /to trash/ }).click();
  await expect(page.getByRole("status")).toContainText("to the NAS trash");
  expect(posts(state, "/api/images/delete")).toEqual([{ image_ids: [1], permanent: false, confirm: false }]);
});

test("Select pages: thumbnails to tick by click, drag, Shift-click, Ctrl+A and Esc", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.goto("/#/series/5");
  await page.getByRole("button", { name: "Select pages" }).click();
  const thumbs = page.getByTestId("series-pick");
  await expect(thumbs).toHaveCount(3);
  await expect(page.getByTestId("series-page")).toHaveCount(0); // the big reading view is put away
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  await expect(bar).toContainText("0 selected");
  await expect(bar.getByRole("button", { name: /🗑 Delete/ })).toBeDisabled();

  const centre = async (n: number) => {
    const box = (await thumbs.nth(n).boundingBox())!;
    return [box.x + box.width / 2, box.y + box.height / 2] as const;
  };
  const tick = (n: number) => page.getByRole("checkbox", { name: `Page ${n}`, exact: true });

  // drag from page 1 over page 3 and back to page 2: the run follows the pointer
  await page.mouse.move(...(await centre(0)));
  await page.mouse.down();
  await page.mouse.move(...(await centre(2)), { steps: 6 });
  await expect(bar).toContainText("3 selected");
  await page.mouse.move(...(await centre(1)), { steps: 4 });
  await page.mouse.up();
  await expect(bar).toContainText("2 selected");
  await expect(tick(1)).toHaveAttribute("aria-checked", "true");
  await expect(tick(2)).toHaveAttribute("aria-checked", "true");
  await expect(tick(3)).toHaveAttribute("aria-checked", "false");

  // a drag that starts on a ticked page unticks
  await page.mouse.move(...(await centre(1)));
  await page.mouse.down();
  await page.mouse.move(...(await centre(0)), { steps: 4 });
  await page.mouse.up();
  await expect(bar).toContainText("0 selected");

  // plain clicks tick one page each; Shift-click fills in between
  await tick(1).click();
  await expect(bar).toContainText("1 selected");
  await tick(3).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("3 selected");
  await tick(2).click();
  await expect(bar).toContainText("2 selected");
  await bar.getByRole("button", { name: "Invert" }).click();
  await expect(bar).toContainText("1 selected");
  await expect(tick(2)).toHaveAttribute("aria-checked", "true");

  await page.keyboard.press("Escape");
  await expect(bar).toContainText("0 selected");
  await page.keyboard.press("ControlOrMeta+a");
  await expect(bar).toContainText("3 selected");

  await bar.getByRole("button", { name: "🗑 Delete 3…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await dialog.getByRole("button", { name: "Move 3 to trash" }).click();
  await expect(page.getByRole("status")).toContainText("Moved 3 artwork(s) to the NAS trash");
  expect(posts(state, "/api/images/delete")).toEqual([{ image_ids: [3, 1, 2], permanent: false, confirm: false }]); // reading order
  await expect(bar).toContainText("0 selected");

  // done selecting: back to reading
  await page.getByRole("button", { name: "Done selecting" }).click();
  await expect(page.getByTestId("series-page")).toHaveCount(3);
  await expect(bar).toBeHidden();
});

test("dragging to the bottom edge scrolls a long series and keeps ticking", async ({ page }) => {
  await mockApi(page);
  const pages = Array.from({ length: 90 }, (_, i) => 500 + i);
  await page.route(/\/api\/series\/6$/, (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ id: 6, title: "Long one", kind: "auto", custom_order: false, size: pages.length, images: pages.map(item), removed: [] }),
    }),
  );
  await page.goto("/#/series/6");
  await page.getByRole("button", { name: "Select pages" }).click();
  const first = (await page.getByRole("checkbox", { name: "Page 1", exact: true }).boundingBox())!;
  const height = page.viewportSize()!.height;
  await page.mouse.move(first.x + first.width / 2, first.y + first.height / 2);
  await page.mouse.down();
  await page.mouse.move(first.x + first.width / 2, height - 20, { steps: 8 }); // over the selection bar, in the edge zone
  await expect.poll(() => page.evaluate(() => window.scrollY), { timeout: 5000 }).toBeGreaterThan(600);
  await page.mouse.move(first.x + first.width / 2 + 1, height - 20);
  await page.mouse.up();
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  const ticked = Number((await bar.locator("b").innerText()).split(" ")[0]);
  expect(ticked).toBeGreaterThan(24); // one screen shows about 18 thumbnails; the rest were ticked while scrolling
  await expect(page.getByRole("checkbox", { name: "Page 1", exact: true })).toHaveAttribute("aria-checked", "true");
});

test("the page bar offers 🔎 Find sources while SauceNAO is on", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.route("**/api/saucenao/status", (route) => route.fulfill({ contentType: "application/json", body: JSON.stringify(SAUCE_ON) }));
  await page.goto("/#/series/5");
  await page.getByRole("checkbox", { name: "Select page 1" }).click();
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  await bar.getByRole("button", { name: "🔎 Find sources…" }).click();
  await expect(page.getByRole("dialog", { name: "Find sources on SauceNAO" })).toBeVisible();
});

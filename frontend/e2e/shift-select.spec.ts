import { expect, type Page, test } from "@playwright/test";
import { mockApi } from "./mock-api";

// Shift-click range selection, in every grid that can be ticked. The rule (src/rangeSelect.ts):
// the anchor is the last picture clicked without Shift; Shift-click gives everything from the
// anchor to the target the anchor's state, and keeps the rest of the selection.

const json = (body: unknown) => ({ contentType: "application/json", body: JSON.stringify(body) });
const item = (id: number) => ({
  id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 1, dup_group: null, missing: false, size_bytes: 1000, format: "png", series: null,
});
const noTextSelected = (page: Page) => page.evaluate(() => window.getSelection()?.toString() ?? "");

test("library: Shift-click ticks the range from the last plain click, and unticks from an unticked anchor", async ({ page }) => {
  await mockApi(page);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await expect(cards).toHaveCount(6);
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  const ticked = () => page.locator(".art-card.selected").evaluateAll((els) => els.map((el) => el.getAttribute("title")));
  const paths = (...ids: number[]) => ids.map((id) => `/library/art/${id}.png`);

  // with nothing ticked, a Shift-click ticks that picture instead of opening it
  await cards.nth(1).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("1 selected");
  await expect(page.getByRole("dialog")).toHaveCount(0);

  // ...and it is the anchor: Shift-click fills 2..5, backwards works too, earlier ticks stay
  await cards.nth(4).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("4 selected");
  expect(await ticked()).toEqual(paths(2, 3, 4, 5));
  await cards.nth(0).click({ modifiers: ["Shift"] }); // the anchor is still picture 2
  await expect(bar).toContainText("5 selected");
  expect(await ticked()).toEqual(paths(1, 2, 3, 4, 5));
  expect(await noTextSelected(page)).toBe("");

  // a plain click that unticks moves the anchor; Shift-click from there unticks the range
  await cards.nth(2).click();
  await expect(bar).toContainText("4 selected");
  await cards.nth(4).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("2 selected");
  expect(await ticked()).toEqual(paths(1, 2));

  // the tick circle takes Shift too
  await page.getByRole("checkbox", { name: "Select picture 6" }).click();
  await page.getByRole("checkbox", { name: "Select picture 4" }).click({ modifiers: ["Shift"] });
  expect(await ticked()).toEqual(paths(1, 2, 4, 5, 6));
});

test("library: the range covers loaded pictures that are scrolled out of the DOM, across pages", async ({ page }) => {
  await mockApi(page);
  const all = Array.from({ length: 240 }, (_, i) => i + 1);
  await page.route("**/api/search?**", (route) => {
    const second = new URL(route.request().url()).searchParams.get("cursor") === "next";
    const ids = second ? all.slice(120) : all.slice(0, 120);
    return route.fulfill(json({ items: ids.map(item), total: all.length, next_cursor: second ? null : "next", parsed_warnings: [], seed: null, limit: 90 }));
  });
  await page.goto("/#/library");
  const first = page.locator('.art-card[title="/library/art/1.png"]');
  await first.click({ modifiers: ["ControlOrMeta"] });
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  await expect(bar).toContainText("1 selected");

  // scroll to the end: the second page loads and the first rows leave the DOM
  const last = page.locator('.art-card[title="/library/art/240.png"]');
  await expect(async () => {
    await page.mouse.wheel(0, 4000);
    await expect(last).toBeVisible({ timeout: 500 });
  }).toPass();
  await expect(first).toHaveCount(0);
  expect(await page.locator(".art-card").count()).toBeLessThan(240);

  await last.click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("240 selected");
});

test("series list: Shift-click on a card ticks the series in between and opens nothing", async ({ page }) => {
  await mockApi(page);
  const all = [1, 2, 3, 4, 5].map((id) => ({ id, title: `Series ${id}`, kind: "auto", size: 2, cover: item(id) }));
  await page.route(/\/api\/series\?/, (route) => route.fulfill(json({ total: all.length, offset: 0, items: all })));
  await page.goto("/#/series");
  const cards = page.getByTestId("series-card");
  await expect(cards).toHaveCount(5);

  await page.getByRole("checkbox", { name: "Select series Series 2" }).click();
  await cards.nth(4).locator("a").click({ modifiers: ["Shift"] });
  const bar = page.getByRole("toolbar", { name: "Series actions" });
  await expect(bar).toContainText("4 selected");
  await expect(page.locator(".series-card.selected")).toHaveCount(4);
  await expect(cards.nth(0)).not.toHaveClass(/selected/);
  expect(page.url()).toMatch(/#\/series$/); // no series opened, no new window
  expect(page.context().pages()).toHaveLength(1);
  expect(await noTextSelected(page)).toBe("");

  // untick the last one, then Shift-click back: the range is unticked
  await page.getByRole("checkbox", { name: "Select series Series 5" }).click();
  await page.getByRole("checkbox", { name: "Select series Series 3" }).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("1 selected");
});

test("series page: Shift-click on a page's tick circle ticks the pages in between", async ({ page }) => {
  await mockApi(page);
  const pages = [3, 1, 2, 8, 9];
  await page.route(/\/api\/series\/5$/, (route) =>
    route.fulfill(json({ id: 5, title: "Chapter one", kind: "auto", custom_order: false, size: pages.length, images: pages.map(item), removed: [] })),
  );
  await page.goto("/#/series/5");
  await expect(page.getByTestId("series-page")).toHaveCount(5);
  await page.getByRole("checkbox", { name: "Select page 2" }).click();
  await page.getByRole("checkbox", { name: "Select page 4" }).click({ modifiers: ["Shift"] });
  await expect(page.getByRole("toolbar", { name: "Page actions" })).toContainText("3 selected");
  await expect(page.getByRole("checkbox", { name: "Select page 3" })).toHaveAttribute("aria-checked", "true");
  await expect(page.getByRole("checkbox", { name: "Select page 1" })).toHaveAttribute("aria-checked", "false");
  await expect(page.getByRole("checkbox", { name: "Select page 5" })).toHaveAttribute("aria-checked", "false");
});

test("Select pages: Shift-click from an unticked anchor unticks the run", async ({ page }) => {
  await mockApi(page);
  const pages = [3, 1, 2, 8, 9];
  await page.route(/\/api\/series\/5$/, (route) =>
    route.fulfill(json({ id: 5, title: "Chapter one", kind: "auto", custom_order: false, size: pages.length, images: pages.map(item), removed: [] })),
  );
  await page.goto("/#/series/5");
  await page.getByRole("button", { name: "Select pages" }).click();
  const tick = (n: number) => page.getByRole("checkbox", { name: `Page ${n}`, exact: true });
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  await page.keyboard.press("ControlOrMeta+a");
  await expect(bar).toContainText("5 selected");
  await tick(2).click(); // unticked: the anchor
  await tick(4).click({ modifiers: ["Shift"] });
  await expect(bar).toContainText("2 selected");
  await expect(tick(1)).toHaveAttribute("aria-checked", "true");
  await expect(tick(5)).toHaveAttribute("aria-checked", "true");
});

test("character pictures: Shift-click ticks the pictures in between", async ({ page }) => {
  await mockApi(page);
  const ids = [15, 14, 13, 12, 11];
  await page.route(/\/api\/characters\/7$/, (route) =>
    route.fulfill(json({
      id: 7, name: "alice", display_name: null, description: null, series: null, aliases: [],
      image_count: ids.length, detections_by_source: { cluster: ids.length }, suggested: 0, clusters: [],
    })),
  );
  await page.route(/\/api\/characters\/7\/spot-check/, (route) => route.fulfill(json({ tag: { id: 7, name: "alice" }, items: [] })));
  await page.route(/\/api\/characters\/7\/images\?/, (route) =>
    route.fulfill(json({ total: ids.length, offset: 0, items: ids.map((id) => ({ image: item(id), source: "cluster", people: 1 })) })),
  );
  await page.goto("/#/character/7");
  const pictures = page.getByTestId("character-picture");
  await expect(pictures).toHaveCount(5);

  await page.getByRole("checkbox", { name: "Select picture 14" }).click();
  await pictures.nth(3).locator(".char-pic-open").click({ modifiers: ["Shift"] }); // the picture itself, not its circle
  await expect(page.getByRole("toolbar", { name: "Picture actions" })).toContainText("3 selected");
  await expect(page.locator(".char-pic.selected")).toHaveCount(3);
  await expect(pictures.nth(0)).not.toHaveClass(/selected/);
  await expect(pictures.nth(4)).not.toHaveClass(/selected/);
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(await noTextSelected(page)).toBe("");
});

test("cluster crops: Shift-click picks the crops in between", async ({ page }) => {
  await mockApi(page);
  await page.route(/\/api\/clusters\/1$/, (route) =>
    route.fulfill(json({
      id: 1, size: 6, image_count: 6, state: "new", named_tag: null,
      detections: [1, 2, 3, 4, 5, 6].map((id) => ({ id, image_id: id, status: "unassigned", confidence: 0.9 })),
    })),
  );
  await page.goto("/#/characters/inbox");
  await page.locator(".cluster-samples").first().click();
  const dialog = page.getByRole("dialog", { name: "Cluster 1" });
  const crops = dialog.locator(".crop");
  await expect(crops).toHaveCount(6);
  await crops.nth(1).click();
  await crops.nth(4).click({ modifiers: ["Shift"] });
  await expect(dialog).toContainText("4 selected");
  await expect(dialog.locator(".crop.picked")).toHaveCount(4);
});

test("touch: taps still tick one picture at a time in Select mode", async ({ browser }) => {
  const context = await browser.newContext({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } });
  const page = await context.newPage();
  await mockApi(page);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await expect(cards).toHaveCount(6);
  await page.getByRole("button", { name: "☐ Select" }).tap();
  await cards.nth(0).tap();
  await cards.nth(3).tap();
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("2 selected");
  await cards.nth(0).tap();
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("1 selected");
  await context.close();
});

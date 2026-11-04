import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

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

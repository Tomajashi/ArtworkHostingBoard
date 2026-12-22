import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const item = (id: number, series: { id: number; title: string; position: number; size: number } | null = null) => ({
  id, path: `/library/comic/page_${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png", series,
});

const SERIES = [
  { id: 5, title: "Chapter one", kind: "auto", size: 3, cover: item(3) },
  { id: 9, title: "Holiday post", kind: "manual", size: 2, cover: item(7) },
];

/** Two series; the list endpoint filters by title and records each request. */
async function shelf(page: Page, state: MockState) {
  const json = (body: unknown) => ({ contentType: "application/json", body: JSON.stringify(body) });
  await page.route(/\/api\/series\?/, (route) => {
    const url = new URL(route.request().url());
    state.calls.push({ method: "GET", path: url.pathname + url.search, body: null });
    const q = (url.searchParams.get("q") ?? "").toLowerCase();
    const items = SERIES.filter((s) => s.title.toLowerCase().includes(q));
    return route.fulfill(json({ total: items.length, offset: 0, items }));
  });
  await page.route(/\/api\/series\/5$/, (route) =>
    route.fulfill(
      json({ id: 5, title: "Chapter one", kind: "auto", custom_order: false, size: 3, images: [3, 1, 2].map((i) => item(i)), removed: [] }),
    ),
  );
  await page.route(/\/api\/series\/bulk\/characters$/, (route) => {
    const body = route.request().postDataJSON() as { series_ids: number[]; characters: string[] };
    state.calls.push({ method: "POST", path: "/api/series/bulk/characters", body });
    return route.fulfill(
      json({
        applied: 5 * body.characters.length,
        images: 5,
        series: body.series_ids.length,
        characters: body.characters.map((name, idx) => ({ id: 200 + idx, name: name.toLowerCase().replaceAll(" ", "_") })),
      }),
    );
  });
}

test("the Series tab lists every series with its cover and page count, and opens one", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.goto("/#/library");
  await page.getByRole("link", { name: "Series", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Series", exact: true })).toBeVisible();
  const cards = page.getByTestId("series-card");
  await expect(cards).toHaveCount(2);
  await expect(cards.first()).toContainText("Chapter one");
  await expect(cards.first()).toContainText("3 pages");
  await expect(cards.nth(1)).toContainText("made by hand");
  await expect(page.locator(".count-pill")).toHaveText("2 series");

  await page.getByRole("textbox", { name: "Find a series" }).fill("holi");
  await expect(cards).toHaveCount(1);
  expect(state.calls.some((c) => c.path.includes("/api/series?") && c.path.includes("q=holi"))).toBeTruthy();

  await page.getByRole("textbox", { name: "Find a series" }).fill("");
  await cards.first().click();
  await expect(page).toHaveURL(/#\/series\/5$/);
  await expect(page.getByRole("link", { name: "‹ Series" })).toBeVisible();
});

test("library cards show which page of a series a picture is", async ({ page }) => {
  await mockApi(page);
  await page.route("**/api/search?**", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        items: [item(1, { id: 5, title: "Chapter one", position: 2, size: 3 }), item(2)],
        total: 2, next_cursor: null, parsed_warnings: [], seed: null, limit: 90,
      }),
    }),
  );
  await page.goto("/#/library");
  const cards = page.getByTestId("art-card");
  await expect(cards).toHaveCount(2);
  await expect(cards.first().locator(".series-badge")).toHaveText("📑 2/3");
  await expect(cards.first().locator(".series-badge")).toHaveAttribute("title", "Chapter one · page 2 of 3");
  await expect(cards.nth(1).locator(".series-badge")).toHaveCount(0);
});

test("bulk assign characters to multiple selected series from the Series tab", async ({ page }) => {
  const state = await mockApi(page);
  await shelf(page, state);
  await page.goto("/#/series");
  await page.getByRole("checkbox", { name: "Select series Chapter one" }).click();
  await page.getByRole("checkbox", { name: "Select series Holiday post" }).click();
  const bar = page.getByRole("toolbar", { name: "Series actions" });
  await bar.getByRole("combobox", { name: "Assign character to selected series" }).fill("Alice");
  await bar.getByRole("button", { name: "Assign", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Assigned alice to 5 picture(s) across 2 series.");
  expect(state.calls.find((c) => c.path === "/api/series/bulk/characters")?.body).toEqual({
    series_ids: [5, 9],
    characters: ["Alice"],
  });
});

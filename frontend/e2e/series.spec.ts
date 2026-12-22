import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const item = (id: number) => ({
  id, path: `/library/comic/page_${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png",
});

type SeriesChar = { id: number; name: string; display_name: string | null; count: number };
type Series = { id: number; title: string; kind: string; custom_order: boolean; images: number[]; removed: number[]; characters: SeriesChar[] };

/** Series 5 holds pictures 3, 1, 2 in that order; the mock keeps its state across requests. */
async function comic(page: Page, state: MockState) {
  const all: Record<number, Series> = {
    5: {
      id: 5,
      title: "Chapter one",
      kind: "auto",
      custom_order: false,
      images: [3, 1, 2],
      removed: [],
      characters: [{ id: 50, name: "wrong_girl", display_name: null, count: 2 }],
    },
  };
  const out = (s: Series) => ({
    id: s.id, title: s.title, kind: s.kind, custom_order: s.custom_order, size: s.images.length,
    images: s.images.map(item), removed: s.removed.map(item), characters: s.characters,
  });
  const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  const log = (method: string, path: string, body: unknown) => state.calls.push({ method, path, body });

  await page.route(/\/api\/images\/\d+\?/, (route) => {
    const id = Number(new URL(route.request().url()).pathname.split("/").pop());
    const holder = Object.values(all).find((s) => s.images.includes(id));
    return route.fulfill(
      json({
        ...item(id), tags: {}, suggested_tags: {}, detections: [], collections: [], similar: [], versions: [], exif: {},
        paths: [{ path: item(id).path, client_path: null, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
        tag_model: null, detect_model: null,
        series: holder && holder.images.length > 1
          ? { id: holder.id, title: holder.title, position: holder.images.indexOf(id) + 1, size: holder.images.length }
          : null,
      }),
    );
  });
  await page.route(/\/api\/series(\/.*)?$/, async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname.replace(/^.*?(?=\/api\/)/, "");
    const body = req.postDataJSON() as { image_ids?: number[]; title?: string } | null;
    const method = req.method();
    if (method !== "GET") log(method, path, body);
    if (path === "/api/series" && method === "POST") {
      const made: Series = { id: 9, title: "page", kind: "manual", custom_order: false, images: body!.image_ids!, removed: [], characters: [] };
      all[9] = made;
      return route.fulfill(json(out(made), 201));
    }
    const m = path.match(/^\/api\/series\/(\d+)(\/.*)?$/);
    const s = m ? all[Number(m[1])] : undefined;
    if (!s) return route.fulfill(json({ detail: "series not found" }, 404));
    const rest = m![2] ?? "";
    if (rest === "" && method === "GET") return route.fulfill(json(out(s)));
    if (rest === "" && method === "PATCH") s.title = body!.title!;
    if (rest === "" && method === "DELETE") {
      delete all[s.id];
      return route.fulfill({ status: 204 });
    }
    if (rest === "/order") {
      s.images = body!.image_ids!;
      s.custom_order = true;
    }
    if (rest === "/images/remove") {
      s.removed.push(...body!.image_ids!);
      s.images = s.images.filter((i) => !body!.image_ids!.includes(i));
    }
    if (rest === "/images") {
      s.removed = s.removed.filter((i) => !body!.image_ids!.includes(i));
      s.images.push(...body!.image_ids!);
    }
    if (rest === "/characters") {
      const b = body as { characters: string[]; image_ids?: number[] };
      const target = b.image_ids ? s.images.filter((i) => b.image_ids!.includes(i)) : s.images;
      const added = b.characters.map((name, idx) => ({
        id: 100 + idx + s.characters.length,
        name: name.toLowerCase().replaceAll(" ", "_"),
        display_name: null,
        count: target.length,
      }));
      for (const c of added) {
        if (!s.characters.some((x) => x.name === c.name)) s.characters.push(c);
      }
      return route.fulfill(
        json({
          applied: target.length * b.characters.length,
          images: target.length,
          characters: added.map((c) => ({ id: c.id, name: c.name })),
        }),
      );
    }
    if (rest === "/characters/remove") {
      const b = body as { tag_ids: number[] };
      const removed = s.characters.filter((c) => b.tag_ids.includes(c.id));
      s.characters = s.characters.filter((c) => !b.tag_ids.includes(c.id));
      return route.fulfill(
        json({
          removed: s.images.length * removed.length,
          images: s.images.length,
          characters: removed.map((c) => ({ id: c.id, name: c.name })),
        }),
      );
    }
    return route.fulfill(json(out(s)));
  });
  return all;
}

const sent = (state: MockState, method: string, suffix: string) =>
  state.calls.filter((c) => c.method === method && c.path.endsWith(suffix)).map((c) => c.body);

const pageNames = (page: Page) => page.getByTestId("series-page").locator(".series-page-name").allTextContents();

test("a picture in a series links to the whole series, read top to bottom in order", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/library");
  await page.getByTestId("art-card").nth(0).click(); // picture 1: page 2 of series 5
  const dialog = page.getByRole("dialog", { name: "Image 1" });
  const link = dialog.getByRole("link", { name: "Series · 2/3 ›" });
  await expect(link).toBeVisible();
  await expect(dialog).toContainText("Chapter one");
  await link.click();

  await expect(page).toHaveURL(/#\/series\/5$/);
  await expect(dialog).toBeHidden();
  await expect(page.getByRole("heading", { name: "Chapter one" })).toBeVisible();
  await expect(page.getByTestId("series-page")).toHaveCount(3);
  expect(await pageNames(page)).toEqual(["page_3.png", "page_1.png", "page_2.png"]);
  await expect(page.getByTestId("series-page").first()).toContainText("1 / 3");

  // a page opens in the detail view, and the arrows walk the series in its order
  await page.getByRole("button", { name: "Open page 2" }).click();
  const detail = page.getByRole("dialog", { name: "Image 1" });
  await expect(detail).toBeVisible();
  await detail.getByRole("button", { name: "Next" }).click();
  await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();
});

test("a picture outside any series shows no series button", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/library");
  await page.getByTestId("art-card").nth(5).click(); // picture 6
  const dialog = page.getByRole("dialog", { name: "Image 6" });
  await expect(dialog.getByRole("heading", { name: "page_6.png" })).toBeVisible();
  await expect(dialog.getByRole("link", { name: /Series ·/ })).toHaveCount(0);
});

test("arrange pages: ↑ ↓ save the new order, ✕ takes a picture out and Put back returns it", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");
  await page.getByRole("button", { name: "Arrange pages" }).click();
  const cards = page.getByTestId("series-card");
  await expect(cards).toHaveCount(3);
  await expect(page.getByRole("button", { name: "Move page 1 up" })).toBeDisabled();

  await page.getByRole("button", { name: "Move page 1 down" }).click();
  await expect(cards.first().locator("img")).toHaveAttribute("src", /thumbs\/1\//);
  await expect.poll(() => sent(state, "PUT", "/api/series/5/order")).toEqual([{ image_ids: [1, 3, 2] }]);
  await page.getByRole("button", { name: "Move page 3 up" }).click();
  await expect.poll(() => sent(state, "PUT", "/api/series/5/order").at(-1)).toEqual({ image_ids: [1, 2, 3] });
  await expect(page.getByText("in your order")).toBeVisible();

  await page.getByRole("button", { name: "Take page 2 out of the series" }).click();
  await expect(page.getByRole("status")).toContainText("won't add it back");
  expect(sent(state, "POST", "/api/series/5/images/remove")).toEqual([{ image_ids: [2] }]);
  await expect(cards).toHaveCount(2);

  await page.getByRole("button", { name: "Done arranging" }).click();
  expect(await pageNames(page)).toEqual(["page_1.png", "page_3.png"]);
  const removed = page.locator("details.series-removed");
  await removed.locator("summary").click();
  await expect(removed).toContainText("Taken out (1)");
  await removed.getByRole("button", { name: "Put back" }).click();
  expect(sent(state, "POST", "/api/series/5/images")).toEqual([{ image_ids: [2] }]);
  await expect(page.getByTestId("series-page")).toHaveCount(3);
  await expect(removed).toBeHidden();
});

test("drag a page onto another to move it there", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");
  await page.getByRole("button", { name: "Arrange pages" }).click();
  const cards = page.getByTestId("series-card");
  await cards.nth(2).dragTo(cards.nth(0));
  await expect.poll(() => sent(state, "PUT", "/api/series/5/order")).toEqual([{ image_ids: [2, 3, 1] }]);
  await expect(cards.nth(0).locator("img")).toHaveAttribute("src", /thumbs\/2\//);
});

test("take a page out from the reading view, rename the series", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");
  await page.getByTestId("series-page").nth(2).getByRole("button", { name: "Take out" }).click();
  expect(sent(state, "POST", "/api/series/5/images/remove")).toEqual([{ image_ids: [2] }]);
  await expect(page.getByTestId("series-page")).toHaveCount(2);

  await page.getByRole("button", { name: "Rename" }).click();
  const box = page.getByRole("textbox", { name: "Series title" });
  await expect(box).toHaveValue("Chapter one");
  await box.fill("The rainy day");
  await box.press("Enter");
  await expect(page.getByRole("heading", { name: "The rainy day" })).toBeVisible();
  expect(sent(state, "PATCH", "/api/series/5")).toEqual([{ title: "The rainy day" }]);
});

test("Not a series dissolves it and goes back to the library", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Not a series" }).click();
  await expect(page).toHaveURL(/#\/library$/);
  await expect(page.getByRole("status")).toContainText("No longer a series");
  expect(state.calls.some((c) => c.method === "DELETE" && c.path === "/api/series/5")).toBeTruthy();
});

test("Make series from a grid selection opens the new series", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/library");
  const cards = page.getByTestId("art-card");
  await cards.nth(3).click({ modifiers: ["Control"] });
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  await expect(bar.getByRole("button", { name: "Make series" })).toBeDisabled(); // one picture is not a series
  await cards.nth(4).click();
  await bar.getByRole("button", { name: "Make series" }).click();

  expect(sent(state, "POST", "/api/series")).toEqual([{ image_ids: [4, 5] }]);
  await expect(page).toHaveURL(/#\/series\/9$/);
  await expect(page.getByRole("status")).toContainText("Made a series of 2 pictures");
  await expect(page.getByTestId("series-page")).toHaveCount(2);
  await expect(page.getByText("MADE BY HAND", { exact: false })).toBeVisible();
});

test("the series page fits a 375px phone: no sideways scroll, arrange buttons reachable", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");
  await expect(page.getByTestId("series-page")).toHaveCount(3);
  const first = (await page.getByTestId("series-page").first().boundingBox())!;
  expect(first.x).toBeGreaterThanOrEqual(15);
  expect(first.x + first.width).toBeLessThanOrEqual(375 - 15);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);

  await page.getByRole("button", { name: "Arrange pages" }).click();
  const down = page.getByRole("button", { name: "Move page 1 down" });
  const box = (await down.boundingBox())!;
  expect(box.x + box.width).toBeLessThanOrEqual(375);
  expect(box.height).toBeGreaterThanOrEqual(24);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);

  // the detail view's series button fits too
  await page.goto("/#/library");
  await page.getByTestId("art-card").nth(1).click();
  const link = page.getByRole("link", { name: "Series · 3/3 ›" });
  await link.scrollIntoViewIfNeeded();
  const linkBox = (await link.boundingBox())!;
  expect(linkBox.x + linkBox.width).toBeLessThanOrEqual(375);
});

test("bulk assign characters to the whole series or to selected pages, and remove existing ones", async ({ page }) => {
  const state = await mockApi(page);
  await comic(page, state);
  await page.goto("/#/series/5");

  // Existing character on the series is shown as a chip and can be removed with ×
  const chips = page.getByTestId("series-character-chip");
  await expect(chips).toHaveCount(1);
  await expect(chips.first()).toContainText("wrong girl");
  await expect(chips.first()).toContainText("2/3");
  await page.getByRole("button", { name: "Remove wrong girl from series" }).click();
  await expect(page.getByRole("status")).toContainText("Removed wrong girl from 3 pages");
  expect(sent(state, "POST", "/api/series/5/characters/remove")).toEqual([{ tag_ids: [50] }]);
  await expect(chips).toHaveCount(0);

  const wholeInput = page.getByRole("combobox", { name: "Assign character to series" });
  await wholeInput.fill("Rem, Ram");
  await page.getByRole("button", { name: "Assign to all 3 pages" }).click();
  await expect(page.getByRole("status")).toContainText("Assigned rem, ram to 3 pages.");
  expect(sent(state, "POST", "/api/series/5/characters")).toEqual([{ characters: ["Rem", "Ram"] }]);
  await expect(chips).toHaveCount(2);

  // Tick pages 1 and 3 and assign a character only to the selected pages
  await page.getByRole("checkbox", { name: "Select page 1" }).click();
  await page.getByRole("checkbox", { name: "Select page 3" }).click();
  const bar = page.getByRole("toolbar", { name: "Page actions" });
  await bar.getByRole("combobox", { name: "Assign character to selected pages" }).fill("Emilia");
  await bar.getByRole("button", { name: "Assign 2", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Assigned emilia to 2 pages.");
  expect(sent(state, "POST", "/api/series/5/characters").at(-1)).toEqual({
    characters: ["Emilia"],
    image_ids: [3, 2],
  });
});

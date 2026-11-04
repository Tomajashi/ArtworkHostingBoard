import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const SAUCE_ON = {
  enabled: true, key_configured: true, consented_at: null, max_rating: "sensitive", min_similarity: 80,
  upload_size: 256, quota: null, cooldown: null, queued: 0,
};

const picture = (id: number, source = "cluster") => ({
  image: {
    id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
    person_count: 1, dup_group: null, missing: false, size_bytes: 1000, format: "png",
  },
  source,
  people: source === "wd14" ? 0 : 1,
});

/** Alice (tag 7) with five pictures; moving takes them off her list. */
async function alice(page: Page, state: MockState) {
  let ids = [15, 14, 13, 12, 11];
  const json = (body: unknown) => ({ contentType: "application/json", body: JSON.stringify(body) });
  await page.route(/\/api\/characters\/7$/, (route) =>
    route.fulfill(
      json({
        id: 7, name: "alice", display_name: null, description: null, series: null, aliases: [],
        image_count: ids.length, detections_by_source: { cluster: ids.length }, suggested: 0, clusters: [],
      }),
    ),
  );
  await page.route(/\/api\/characters\/7\/spot-check/, (route) => route.fulfill(json({ tag: { id: 7, name: "alice" }, items: [] })));
  await page.route(/\/api\/characters\/7\/images\?/, (route) => {
    const offset = Number(new URL(route.request().url()).searchParams.get("offset") ?? 0);
    return route.fulfill(json({ total: ids.length, offset, items: ids.slice(offset, offset + 60).map((id) => picture(id, id === 11 ? "wd14" : "cluster")) }));
  });
  await page.route("**/api/delete/status", (route) =>
    route.fulfill(json({ enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null })),
  );
  await page.route("**/api/images/delete", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; permanent: boolean };
    state.calls.push({ method: "POST", path: "/api/images/delete", body });
    ids = ids.filter((id) => !body.image_ids.includes(id));
    const n = body.image_ids.length;
    return route.fulfill(
      json({ requested: n, trashed_files: n, trashed_images: n, deleted_files: 0, removed_images: 0, errors: [] }),
    );
  });
  await page.route(/\/api\/characters\/7\/images\/move$/, (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; name?: string };
    state.calls.push({ method: "POST", path: "/api/characters/7/images/move", body });
    ids = ids.filter((id) => !body.image_ids.includes(id));
    return route.fulfill(json({ moved: body.image_ids.length, to: body.name ? { id: 8, name: body.name.toLowerCase() } : null }));
  });
}

const moves = (state: MockState) => state.calls.filter((c) => c.path.endsWith("/images/move")).map((c) => c.body);

test("a character's page lists its pictures, and ✕ takes one off the character", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.goto("/#/character/7");
  const pictures = page.getByTestId("character-picture");
  await expect(page.getByRole("heading", { name: "Pictures (5)" })).toBeVisible();
  await expect(pictures).toHaveCount(5);
  await expect(pictures.last()).toContainText("WD14 tag");

  await page.getByRole("button", { name: "Remove picture 13 from alice" }).click();
  await expect(page.getByRole("status")).toContainText("Removed 1 picture from alice.");
  expect(moves(state)).toEqual([{ image_ids: [13] }]);
  await expect(pictures).toHaveCount(4);
  await expect(page.getByRole("heading", { name: "Pictures (4)" })).toBeVisible();
});

test("tick pictures and move them all to another character", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.goto("/#/character/7");
  const pictures = page.getByTestId("character-picture");
  await expect(pictures).toHaveCount(5);

  await page.getByRole("checkbox", { name: "Select picture 15" }).click();
  await pictures.nth(2).locator(".char-pic-open").click(); // with a selection, a click ticks too
  const bar = page.getByRole("toolbar", { name: "Picture actions" });
  await expect(bar).toContainText("2 selected");
  await bar.getByRole("textbox", { name: "Move to character" }).fill("Bob");
  await bar.getByRole("button", { name: "Move 2", exact: true }).click();

  await expect(page.getByRole("status")).toContainText("Moved 2 pictures to bob.");
  expect(moves(state)).toEqual([{ image_ids: [15, 13], name: "Bob" }]);
  await expect(pictures).toHaveCount(3);
  await expect(bar).toBeHidden();
});

test("Move… on one picture selects just it and puts the cursor in the move box", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.goto("/#/character/7");
  await page.getByTestId("character-picture").nth(1).getByRole("button", { name: "Move…" }).click();
  const box = page.getByRole("toolbar", { name: "Picture actions" }).getByRole("textbox", { name: "Move to character" });
  await expect(box).toBeFocused();
  await page.keyboard.type("Carol");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("status")).toContainText("Moved 1 picture to carol.");
  expect(moves(state)).toEqual([{ image_ids: [14], name: "Carol" }]);
});

test("ticked pictures can be deleted from the NAS in one go", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.goto("/#/character/7");
  const pictures = page.getByTestId("character-picture");
  await expect(pictures).toHaveCount(5);

  await page.getByRole("checkbox", { name: "Select picture 14" }).click();
  await page.getByRole("checkbox", { name: "Select picture 12" }).click();
  await page.getByRole("toolbar", { name: "Picture actions" }).getByRole("button", { name: "🗑 Delete 2…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Delete 2 artworks?");
  await dialog.getByRole("button", { name: "Move 2 to trash" }).click();

  await expect(page.getByRole("status")).toContainText("Moved 2 artwork(s) to the NAS trash");
  expect(state.calls.find((c) => c.path === "/api/images/delete")?.body).toEqual({ image_ids: [14, 12], permanent: false, confirm: false });
  await expect(dialog).toBeHidden();
  await expect(pictures).toHaveCount(3);
  await expect(page.getByRole("heading", { name: "Pictures (3)" })).toBeVisible();
  expect(moves(state)).toEqual([]); // deleting is not a move
});

test("the move box's suggestions open upwards, fully on screen, and picking one moves", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto("/#/character/7");
  await page.getByRole("checkbox", { name: "Select picture 15" }).click();
  const box = page.getByRole("toolbar", { name: "Picture actions" }).getByRole("textbox", { name: "Move to character" });
  await box.fill("r");
  const list = page.getByRole("listbox");
  await expect(list.getByRole("option")).toHaveCount(2);

  const [listBox, inputBox] = [await list.boundingBox(), await box.boundingBox()];
  expect(listBox!.y).toBeGreaterThanOrEqual(0);
  expect(listBox!.y + listBox!.height).toBeLessThanOrEqual(inputBox!.y); // above the input, inside the window
  await list.getByRole("option", { name: /rem \(re:zero\)|rem_\(re:zero\)/ }).click();
  await expect(page.getByRole("status")).toContainText("Moved 1 picture to rem (re:zero).");
  expect(moves(state)).toEqual([{ image_ids: [15], name: "rem_(re:zero)" }]);
});

test("the picture bar offers 🔎 Find sources while SauceNAO is on", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.route("**/api/saucenao/status", (route) => route.fulfill({ contentType: "application/json", body: JSON.stringify(SAUCE_ON) }));
  await page.goto("/#/character/7");
  await page.getByRole("checkbox", { name: "Select picture 15" }).click();
  const bar = page.getByRole("toolbar", { name: "Picture actions" });
  await bar.getByRole("button", { name: "🔎 Find sources…" }).click();
  await expect(page.getByRole("dialog", { name: "Find sources on SauceNAO" })).toBeVisible();
});

import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const SAUCE_ON = {
  enabled: true, key_configured: true, consented_at: null, max_rating: "sensitive", min_similarity: 80,
  upload_size: 256, quota: null, cooldown: null, queued: 0,
};

const picture = (id: number, source = "cluster", verified = source === "manual", confidence = verified ? 1.0 : 0.85) => ({
  image: {
    id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
    person_count: 1, dup_group: null, missing: false, size_bytes: 1000, format: "png",
  },
  source,
  people: source === "wd14" ? 0 : 1,
  verified,
  confidence,
});

/** Alice (tag 7) with five pictures; moving/verifying updates her list. */
async function alice(page: Page, state: MockState) {
  let rows = [
    picture(15, "manual", true, 1.0),
    picture(14, "knn", false, 0.91),
    picture(13, "cluster", false, 0.82),
    picture(12, "knn", false, 0.64),
    picture(11, "wd14", false, 0.75),
  ];
  const json = (body: unknown) => ({ contentType: "application/json", body: JSON.stringify(body) });
  await page.route(/\/api\/characters\/7$/, (route) =>
    route.fulfill(
      json({
        id: 7, name: "alice", display_name: null, description: null, series: null, aliases: [],
        image_count: rows.length, detections_by_source: { cluster: rows.length }, suggested: 0, clusters: [],
      }),
    ),
  );
  await page.route(/\/api\/characters\/7\/spot-check/, (route) => route.fulfill(json({ tag: { id: 7, name: "alice" }, items: [] })));
  await page.route(/\/api\/characters\/7\/images\?/, (route) => {
    const params = new URL(route.request().url()).searchParams;
    const offset = Number(params.get("offset") ?? 0);
    const verified = params.get("verified") ?? "all";
    const sort = params.get("sort") ?? "newest";
    let filtered = rows.filter((r) =>
      verified === "verified" ? r.verified : verified === "unverified" ? !r.verified : true,
    );
    if (sort === "oldest") filtered = [...filtered].sort((a, b) => a.image.id - b.image.id);
    else if (sort === "confidence_desc") filtered = [...filtered].sort((a, b) => b.confidence - a.confidence || b.image.id - a.image.id);
    else if (sort === "confidence_asc") filtered = [...filtered].sort((a, b) => a.confidence - b.confidence || b.image.id - a.image.id);
    else filtered = [...filtered].sort((a, b) => b.image.id - a.image.id);
    return route.fulfill(json({ total: filtered.length, offset, items: filtered.slice(offset, offset + 60) }));
  });
  await page.route("**/api/delete/status", (route) =>
    route.fulfill(json({ enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null })),
  );
  await page.route("**/api/images/delete", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; permanent: boolean };
    state.calls.push({ method: "POST", path: "/api/images/delete", body });
    rows = rows.filter((r) => !body.image_ids.includes(r.image.id));
    const n = body.image_ids.length;
    return route.fulfill(
      json({ queued: true, job: 41, worker_online: true, requested: n }),
    );
  });
  await page.route(/\/api\/characters\/7\/images\/move$/, (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; name?: string };
    state.calls.push({ method: "POST", path: "/api/characters/7/images/move", body });
    rows = rows.filter((r) => !body.image_ids.includes(r.image.id));
    return route.fulfill(json({ moved: body.image_ids.length, to: body.name ? { id: 8, name: body.name.toLowerCase() } : null }));
  });
  await page.route(/\/api\/characters\/7\/images\/verify$/, (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[] };
    state.calls.push({ method: "POST", path: "/api/characters/7/images/verify", body });
    const ids = new Set(body.image_ids);
    rows = rows.map((r) => (ids.has(r.image.id) ? { ...r, source: "manual", verified: true, confidence: 1.0 } : r));
    return route.fulfill(json({ verified: body.image_ids.length }));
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
  await bar.getByRole("combobox", { name: "Move to character" }).fill("Bob");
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
  const box = page.getByRole("toolbar", { name: "Picture actions" }).getByRole("combobox", { name: "Move to character" });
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

  await expect(page.getByRole("status")).toContainText("Moving 2 artwork(s) to the NAS trash");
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
  const box = page.getByRole("toolbar", { name: "Picture actions" }).getByRole("combobox", { name: "Move to character" });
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

test("character pictures can be filtered by verified status and sorted by confidence", async ({ page }) => {
  const state = await mockApi(page);
  await alice(page, state);
  await page.goto("/#/character/7");
  const pictures = page.getByTestId("character-picture");
  await expect(pictures).toHaveCount(5);
  await expect(pictures.first()).toContainText("✓ Verified");

  const filter = page.getByRole("group", { name: "Verification filter" });
  await filter.getByRole("button", { name: "Verified", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Pictures (1)" })).toBeVisible();
  await expect(pictures).toHaveCount(1);

  await filter.getByRole("button", { name: "Unverified", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Pictures (4)" })).toBeVisible();
  await expect(pictures).toHaveCount(4);

  const sort = page.getByRole("combobox", { name: "Sort pictures" });
  await sort.selectOption("confidence_asc");
  await expect(pictures.first()).toContainText("64%");
  await expect(pictures.last()).toContainText("91%");

  await sort.selectOption("confidence_desc");
  await expect(pictures.first()).toContainText("91%");
  await expect(pictures.last()).toContainText("64%");

  // Verifying a picture while on Unverified removes it from the unverified list
  await page.getByRole("button", { name: "Verify picture 14 as alice" }).click();
  await expect(page.getByRole("status")).toContainText("Verified 1 picture as alice.");
  expect(state.calls.filter((c) => c.path.endsWith("/images/verify")).map((c) => c.body)).toEqual([{ image_ids: [14] }]);
  await expect(pictures).toHaveCount(3);
  await expect(page.getByRole("heading", { name: "Pictures (3)" })).toBeVisible();

  // Switch to Verified and confirm it now has 2 verified pictures
  await filter.getByRole("button", { name: "Verified", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Pictures (2)" })).toBeVisible();
  await expect(pictures).toHaveCount(2);
});

test("Check missing characters modal previews and removes non-present character tags", async ({ page }) => {
  const state = await mockApi(page);
  await page.route(/\/api\/characters\?/, (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ total: 1, offset: 0, items: [{ id: 7, name: "alice", display_name: null, count: 5, series: null, sample_image_ids: [1] }] }) }),
  );
  await page.route(/\/api\/characters\/prune-missing$/, (route) => {
    const body = route.request().postDataJSON() as { dry_run: boolean; include_unassigned: boolean };
    state.calls.push({ method: "POST", path: "/api/characters/prune-missing", body });
    const count = body.include_unassigned ? 5 : 2;
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        dry_run: body.dry_run,
        images_checked: 20,
        images_affected: count,
        tags_removed: count,
        reasons: {
          no_people: 1,
          other_characters_only: 1,
          stale_derived: 0,
          no_matching_detection: body.include_unassigned ? 3 : 0,
        },
        samples: [{ image_id: 1, tag_id: 7, character: "alice", source: "wd14", reason: "no_people" }],
      }),
    });
  });

  await page.goto("/#/characters/named");
  await page.getByRole("button", { name: "Check missing characters…" }).click();
  const dialog = page.getByRole("dialog", { name: "Check missing characters" });
  await expect(dialog).toContainText("found 2 character tag(s)");

  await dialog.getByRole("checkbox").check();
  await expect(dialog).toContainText("found 5 character tag(s)");

  await dialog.getByRole("button", { name: "Remove 5 character tag(s)" }).click();
  await expect(page.getByRole("status")).toContainText("Removed 5 non-present character tag(s) from 5 image(s).");
  await expect(dialog).toBeHidden();
  expect(state.calls.filter((c) => c.path === "/api/characters/prune-missing").at(-1)?.body).toEqual({
    dry_run: false,
    include_unassigned: true,
  });
});

import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const ON = { enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null };
const OFF = { ...ON, enabled: false, allow_delete: false, reason: "Deleting is turned off. Set ALLOW_DELETE=true." };

const item = (id: number) => ({
  id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png",
});

const DONE = { id: 41, status: "done", finished: true, error: null, result: { errors: [] as string[] } };

/** A library of six images; POST /api/images/delete hides them from later searches and queues job 41. */
async function library(page: Page, state: MockState, status = ON) {
  let ids = [1, 2, 3, 4, 5, 6];
  const job = {
    report: { ...DONE, status: "running", finished: false } as Record<string, unknown>,
    /** The worker is done; `restored` are pictures it could not delete (back in the library). */
    finish(report: Record<string, unknown>, restored: number[] = []) {
      ids = [...ids, ...restored].sort((a, b) => a - b);
      job.report = report;
    },
  };
  await page.route("**/api/search?**", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ items: ids.map(item), total: ids.length, next_cursor: null, parsed_warnings: [], seed: null, limit: 90 }),
    }),
  );
  await page.route("**/api/delete/status", (route) => route.fulfill({ contentType: "application/json", body: JSON.stringify(status) }));
  await page.route(/\/api\/images\/\d+\?/, (route) => {
    const id = Number(new URL(route.request().url()).pathname.split("/").pop());
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        ...item(id), tags: {}, suggested_tags: {}, detections: [], collections: [], similar: [], versions: [], exif: {},
        paths: [{ path: `/library/art/${id}.png`, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
        tag_model: null, detect_model: null,
      }),
    });
  });
  await page.route("**/api/images/delete", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[]; permanent: boolean };
    state.calls.push({ method: "POST", path: "/api/images/delete", body });
    ids = ids.filter((id) => !body.image_ids.includes(id));
    // the server hides the pictures and queues a worker job; the answer comes at once
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ queued: true, job: 41, worker_online: true, requested: body.image_ids.length }),
    });
  });
  await page.route("**/api/delete/jobs?**", (route) => {
    state.calls.push({ method: "GET", path: "/api/delete/jobs", body: null });
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ jobs: [job.report] }) });
  });
  return job;
}

test("delete selected artwork from the grid: moves it to the NAS trash", async ({ page }) => {
  const state = await mockApi(page);
  await library(page, state);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await expect(cards).toHaveCount(6);
  await cards.nth(1).click({ modifiers: ["Control"] });
  await cards.nth(3).click();
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("2 selected");

  await page.getByRole("button", { name: "🗑 Delete…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Delete 2 artworks?");
  await expect(dialog.getByRole("radio", { name: /Move to the NAS trash/ })).toBeChecked();
  await dialog.getByRole("button", { name: "Move 2 to trash" }).click();

  await expect(page.getByRole("status")).toContainText("Moving 2 artwork(s) to the NAS trash in the background");
  expect(state.calls.find((c) => c.path === "/api/images/delete")?.body).toEqual({ image_ids: [2, 4], permanent: false, confirm: false });
  await expect(dialog).toBeHidden();
  await expect(cards).toHaveCount(4);
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toBeHidden();
});

test("delete permanently from the detail view, then the next artwork is shown", async ({ page }) => {
  const state = await mockApi(page);
  await library(page, state);
  await page.goto("/#/library");
  await page.locator(".art-card").nth(2).click();
  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible();

  await page.getByRole("button", { name: "🗑 Delete…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Delete this artwork?");
  await dialog.getByRole("radio", { name: /Delete permanently/ }).check();
  await dialog.getByRole("button", { name: "Delete 1 permanently" }).click();

  await expect(page.getByRole("status")).toContainText("Deleting 1 artwork(s) from the NAS permanently");
  expect(state.calls.find((c) => c.path === "/api/images/delete")?.body).toEqual({ image_ids: [3], permanent: true, confirm: true });
  await expect(page.getByRole("dialog", { name: "Image 4" })).toBeVisible();
  await expect(page.locator(".art-card")).toHaveCount(5);
});

test("Escape cancels the delete dialog without closing the detail view", async ({ page }) => {
  const state = await mockApi(page);
  await library(page, state);
  await page.goto("/#/library");
  await page.locator(".art-card").first().click();
  await page.keyboard.press("Delete");
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(page.getByRole("dialog", { name: "Image 1" })).toBeVisible();
  expect(state.calls.some((c) => c.path === "/api/images/delete")).toBeFalsy();
});

test("delete is disabled with the reason when deleting is off", async ({ page }) => {
  const state = await mockApi(page);
  await library(page, state, OFF);
  await page.goto("/#/library");
  await page.locator(".art-card").first().click({ modifiers: ["Control"] });
  await page.getByRole("button", { name: "🗑 Delete…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Deleting is off.");
  await expect(dialog.getByRole("button", { name: "Move 1 to trash" })).toBeDisabled();
});

test("the dialog closes at once; a delete that fails in the worker is reported and the pictures return", async ({ page }) => {
  const state = await mockApi(page);
  const job = await library(page, state);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await cards.nth(1).click({ modifiers: ["Control"] });
  await cards.nth(3).click();
  await page.getByRole("button", { name: "🗑 Delete…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await dialog.getByRole("button", { name: "Move 2 to trash" }).click();

  // the job is still running: the UI is free and the pictures are gone from the grid
  await expect(dialog).toBeHidden();
  await expect(cards).toHaveCount(4);
  await expect(page.getByRole("status")).toContainText("in the background");
  await cards.first().click();
  await expect(page.getByRole("dialog", { name: "Image 1" })).toBeVisible();
  await page.keyboard.press("Escape");

  job.finish({ ...DONE, status: "failed", error: "ALLOW_DELETE is on but the library is mounted read-only." }, [2, 4]);
  await expect(page.getByRole("status")).toContainText("Not everything was deleted: ALLOW_DELETE is on but the library is mounted read-only");
  await expect(cards).toHaveCount(6);

  // once it is finished nobody keeps asking
  const asked = state.calls.filter((c) => c.path === "/api/delete/jobs").length;
  await page.waitForTimeout(2500);
  expect(state.calls.filter((c) => c.path === "/api/delete/jobs").length).toBe(asked);
});

test("a finished delete with problems names the files", async ({ page }) => {
  const state = await mockApi(page);
  const job = await library(page, state);
  job.finish({ ...DONE, result: { errors: ["/library/art/2.png no longer exists"] } }, [2]);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await cards.nth(1).click({ modifiers: ["Control"] });
  await page.getByRole("button", { name: "🗑 Delete…" }).click();
  await page.getByRole("dialog", { name: "Delete artwork" }).getByRole("button", { name: "Move 1 to trash" }).click();
  await expect(page.getByRole("status")).toContainText("Not everything was deleted: /library/art/2.png no longer exists");
});

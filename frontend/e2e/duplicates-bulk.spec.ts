import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const member = (id: number, w: number, recommended: boolean) => ({
  id, width: w, height: w, size_bytes: w * 1000, format: "png", rating: "general", favorite: false,
  file_mtime: 1_700_000_000, tags: 5, recommended, distance: recommended ? 0 : 3,
  paths: [{ id: id * 10, path: `/library/art/${id}.png`, size_bytes: w * 1000, mtime: 1 }],
});
const ON = { enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null };

async function duplicates(page: Page, state: MockState, kind: string) {
  let groups = [
    { group: "g1", items: [member(1, 2000, true), member(2, 1000, false), member(3, 900, false)] },
    { group: "g2", items: [member(4, 1500, true), member(5, 800, false)] },
  ];
  await page.route("**/api/duplicates?**", (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ kind, total: 37, groups, delete: ON }) }),
  );
  await page.route("**/api/duplicates/resolve", (route) => {
    const body = route.request().postDataJSON();
    state.calls.push({ method: "POST", path: "/api/duplicates/resolve", body });
    groups = groups.filter((g) => !g.items.some((m) => m.id === body.keep));
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ trashed_images: body.trash_images.length, merged_tags: 0, trashed_paths: 0, errors: [] }) });
  });
  await page.route("**/api/duplicates/summary**", (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ kind, groups: 37, versions: 51, delete: ON }) }),
  );
  await page.route("**/api/duplicates/resolve-all", (route) => {
    state.calls.push({ method: "POST", path: "/api/duplicates/resolve-all", body: route.request().postDataJSON() });
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ queued: true, job: 9, groups: 37, versions: 51 }) });
  });
}

test("variants: select all, then delete the selection across groups", async ({ page }) => {
  const state = await mockApi(page);
  await duplicates(page, state, "variants");
  await page.goto("/#/duplicates/variants");
  const groups = page.getByTestId("dup-group");
  await expect(groups).toHaveCount(2);
  await expect(groups.nth(0).getByRole("button", { name: "Delete 0 versions" })).toBeVisible(); // nothing preselected
  const bar = page.getByTestId("dup-bulk");
  await bar.getByRole("button", { name: "Select all", exact: true }).click();
  await expect(groups.nth(0).getByRole("button", { name: "Delete 2 versions" })).toBeVisible();
  await expect(groups.nth(1).getByRole("button", { name: "Delete 1 version" })).toBeVisible();

  page.once("dialog", (d) => void d.accept());
  await bar.getByRole("button", { name: "Delete selected (3 in 2 groups)" }).click();
  await expect(page.getByRole("status")).toContainText("Moved 3 version(s) to the trash");
  const calls = state.calls.filter((c) => c.path === "/api/duplicates/resolve").map((c) => c.body);
  expect(calls).toEqual([
    { keep: 1, trash_images: [2, 3], merge_metadata: true },
    { keep: 4, trash_images: [5], merge_metadata: true },
  ]);
});

test("same image: per-group select all toggles, select none clears the page", async ({ page }) => {
  const state = await mockApi(page);
  await duplicates(page, state, "similar");
  await page.goto("/#/duplicates/similar");
  const first = page.getByTestId("dup-group").nth(0);
  await expect(first.getByRole("button", { name: "Delete 2 versions" })).toBeVisible(); // preselected
  await first.getByRole("button", { name: "select none" }).click();
  await expect(first.getByRole("button", { name: "Delete 0 versions" })).toBeVisible();
  await first.getByRole("button", { name: "select all but the kept one" }).click();
  await expect(first.getByRole("button", { name: "Delete 2 versions" })).toBeVisible();
  await page.getByTestId("dup-bulk").getByRole("button", { name: "Select none" }).click();
  await expect(page.getByTestId("dup-bulk").getByRole("button", { name: /Delete selected \(0 in 0 groups\)/ })).toBeDisabled();
});

test("delete in all groups asks with the real counts, then queues the job", async ({ page }) => {
  const state = await mockApi(page);
  await duplicates(page, state, "variants");
  await page.goto("/#/duplicates/variants");
  await page.getByTestId("dup-bulk").getByRole("button", { name: "Delete in all 37 groups…" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete in all groups" });
  await expect(dialog).toContainText("Delete in all 37 groups?");
  await expect(dialog).toContainText("51 versions");
  await expect(dialog).toContainText("Variants are different pictures");
  await dialog.getByRole("button", { name: "Move 51 versions to trash" }).click();
  await expect(page.getByRole("status")).toContainText("Working through 37 groups in the background");
  expect(state.calls.find((c) => c.path === "/api/duplicates/resolve-all")?.body).toEqual({ kind: "variants", merge_metadata: true, confirm: true });
});

import { expect, test } from "@playwright/test";
import { mockApi } from "./mock-api";

const member = (id: number, w: number, fmt: string, recommended: boolean) => ({
  id, width: w, height: w, size_bytes: w * 1000, format: fmt, rating: "general", favorite: false,
  file_mtime: 1_700_000_000, tags: 12, recommended, distance: recommended ? 0 : 2,
  paths: [{ id: id * 10, path: `/library/art/${id}.${fmt}`, size_bytes: w * 1000, mtime: 1 }],
});

test("keep the recommended version and delete the other", async ({ page }) => {
  const state = await mockApi(page);
  let groups = [{ group: "dup:1", items: [member(1, 2000, "png", true), member(2, 1000, "jpeg", false)] }];
  const status = { enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null };
  await page.route("**/api/duplicates?**", (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ kind: "similar", total: groups.length, groups, delete: status, max_distance: 4 }) }),
  );
  await page.route("**/api/duplicates/resolve", (route) => {
    state.calls.push({ method: "POST", path: "/api/duplicates/resolve", body: route.request().postDataJSON() });
    groups = [];
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ trashed_images: 1, merged_tags: 0, trashed_paths: 1, errors: [] }) });
  });

  await page.goto("/#/duplicates/similar");
  const group = page.getByTestId("dup-group");
  await expect(group).toContainText("recommended");
  await expect(group).toContainText("2000×2000");
  await group.getByRole("button", { name: "Delete 1 version" }).click();
  await expect(page.getByRole("status")).toContainText("Moved 1 version(s) to the trash");
  const call = state.calls.find((c) => c.path === "/api/duplicates/resolve");
  expect(call?.body).toEqual({ keep: 1, trash_images: [2], merge_metadata: true });
  await expect(page.getByText("No duplicates")).toBeVisible();
});

test("delete buttons are disabled with an explanation when deleting is off", async ({ page }) => {
  await mockApi(page);
  const status = { enabled: false, allow_delete: false, library_writable: false, trash_dir: ".artwork-board-trash", reason: "Deleting is turned off." };
  await page.route("**/api/duplicates?**", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ kind: "similar", total: 1, groups: [{ group: "dup:1", items: [member(1, 2000, "png", true), member(2, 900, "jpeg", false)] }], delete: status }),
    }),
  );
  await page.goto("/#/duplicates/similar");
  await expect(page.getByText("Deleting is off.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Delete 1 version" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Not duplicates" })).toBeEnabled();
});

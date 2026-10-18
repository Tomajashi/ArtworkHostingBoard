import { expect, test } from "@playwright/test";
import { mockApi } from "./mock-api";

test("accept a suggested name, then find the character in search", async ({ page }) => {
  const state = await mockApi(page);
  await page.goto("/#/characters/inbox");
  const card = page.getByTestId("cluster-card").filter({ hasText: "CLUSTER 1" });
  await expect(card).toContainText("rem (re:zero)?");
  await card.getByRole("button", { name: "Accept" }).click();
  await expect(page.getByRole("status")).toContainText("Named rem (re:zero): 6 detection(s) tagged");

  const call = state.calls.find((c) => c.path === "/api/clusters/1/name");
  expect(call?.body).toMatchObject({ name: "rem_(re:zero)" });

  await page.goto("/#/library?q=character:rem_(re:zero)");
  await expect(page.getByTestId("art-card")).toHaveCount(3);
});

test("name an unknown cluster with a new name, then merge another cluster into it", async ({ page }) => {
  const state = await mockApi(page);
  await page.goto("/#/characters/inbox");
  const second = page.getByTestId("cluster-card").filter({ hasText: "CLUSTER 2" });
  await second.getByLabel("Name for cluster 2").fill("Obscure Girl");
  await second.locator("form").getByRole("button", { name: "Name" }).click();
  await expect(page.getByRole("status")).toContainText("obscure girl");

  // merge cluster 1 into the now-named cluster 2 via "Same as…"
  state.clusters.find((c) => c.id === 1)!.suggested_name = null;
  await page.reload();
  const first = page.getByTestId("cluster-card").filter({ hasText: "CLUSTER 1" });
  await first.getByRole("button", { name: "Same as…" }).click();
  await first.getByLabel("Name for cluster 1").fill("obscure_girl");
  await first.locator("form").getByRole("button", { name: "Merge" }).click();
  await expect(page.getByRole("status")).toContainText("Merged into obscure girl");
  expect(state.calls.some((c) => c.path === "/api/clusters/1/merge?into=2")).toBeTruthy();
});

test("search box autocompletes and submits a booru query", async ({ page }) => {
  const state = await mockApi(page);
  await page.goto("/#/library");
  const box = page.getByLabel("Search");
  await box.fill("blue_eyes re");
  await expect(page.getByRole("option").first()).toBeVisible();
  await page.getByRole("option", { name: /rem \(re:zero\)/ }).click();
  await expect(box).toHaveValue("blue_eyes character:rem_(re:zero) ");
  await box.press("Enter");
  await expect(page).toHaveURL(/q=blue_eyes\+character%3Arem_%28re%3Azero%29/);
  expect(state.calls.some((c) => c.path.startsWith("/api/search?q=blue_eyes%20character%3Arem_(re%3Azero)"))).toBeTruthy();
});

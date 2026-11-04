import { expect, test } from "@playwright/test";
import { mockApi } from "./mock-api";

test("Select mode ticks pictures with plain clicks; Done selecting ends it", async ({ page }) => {
  await mockApi(page);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await expect(cards).toHaveCount(6);

  await page.getByRole("button", { name: "☐ Select" }).click();
  await expect(page.getByText("Click pictures to tick them")).toBeVisible();
  await cards.nth(0).click();
  await cards.nth(2).click();
  const bar = page.getByRole("toolbar", { name: "Selection actions" });
  await expect(bar).toContainText("2 selected");
  await expect(page.getByRole("dialog")).toHaveCount(0); // the clicks ticked, nothing opened

  await page.getByRole("button", { name: "✓ Done selecting" }).click();
  await expect(bar).toBeHidden();
  await expect(page.getByRole("button", { name: "☐ Select" })).toBeVisible();
  await cards.nth(1).click(); // back to normal: a click opens the picture
  await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();
});

test("Select mode can select every loaded picture at once", async ({ page }) => {
  await mockApi(page);
  await page.goto("/#/library");
  await expect(page.locator(".art-card")).toHaveCount(6);
  await page.getByRole("button", { name: "☐ Select" }).click();
  await page.getByRole("button", { name: "select all 6 loaded" }).click();
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("6 selected");
});

test("the tick circle on a card starts a selection without Ctrl", async ({ page }) => {
  await mockApi(page);
  await page.goto("/#/library");
  await page.locator(".art-card").nth(1).hover();
  await page.getByRole("checkbox", { name: "Select picture 2" }).click();
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("1 selected");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await page.locator(".art-card").nth(3).click(); // while selecting, a plain click ticks too
  await expect(page.getByRole("toolbar", { name: "Selection actions" })).toContainText("2 selected");
});

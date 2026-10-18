import { expect, test } from "@playwright/test";
import { mockApi } from "./mock-api";

// 60x240 portrait thumbnail: tall art is what used to spill out of character cards.
const TALL =
  "iVBORw0KGgoAAAANSUhEUgAAADwAAADwCAIAAADTtJDqAAABBUlEQVR4nO3OQQ3AIAAAMUD15CAHWfOwx5ElrYLO8+zxN+t24AvpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6Qr0hXpinRFuiJdka5IV6QrLwEaA8AL4NE5AAAAAElFTkSuQmCC";

for (const width of [2560, 1366, 375]) {
  test(`character cards keep art inside the card at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    await mockApi(page);
    await page.route("**/thumbs/**", (route) =>
      route.fulfill({ status: 200, contentType: "image/png", body: Buffer.from(TALL, "base64") }),
    );
    const names = ["bocchi", "a_very_long_original_character_name_that_keeps_going_and_going", "rem", "ganyu", "frieren", "fern"];
    await page.route("**/api/characters?**", (route) =>
      route.fulfill({
        contentType: "application/json",
        body: JSON.stringify({
          total: names.length,
          items: names.map((name, i) => ({
            id: i + 1, name, display_name: null, count: 10 + i, series: null,
            sample_image_ids: [1, 2, 3, 4].slice(0, 1 + (i % 4)),
          })),
        }),
      }),
    );
    await page.goto("/#/characters/named");
    const cards = page.getByTestId("character-card");
    await expect(cards).toHaveCount(names.length);
    await page.waitForFunction(() => [...document.images].every((img) => img.complete && img.naturalWidth > 0));

    const boxes = [];
    for (let i = 0; i < names.length; i++) {
      const card = cards.nth(i);
      const cardBox = (await card.boundingBox())!;
      const thumbs = (await card.locator(".character-thumbs").boundingBox())!;
      const label = (await card.locator(".character-label").boundingBox())!;
      // the mosaic is square, inside the card, and ends above the name
      expect(Math.abs(thumbs.width - thumbs.height)).toBeLessThan(2);
      expect(thumbs.y + thumbs.height).toBeLessThanOrEqual(label.y + 0.5);
      expect(label.y + label.height).toBeLessThanOrEqual(cardBox.y + cardBox.height + 0.5);
      for (const img of await card.locator("img").all()) {
        const b = (await img.boundingBox())!;
        expect(b.y + b.height).toBeLessThanOrEqual(thumbs.y + thumbs.height + 0.5);
      }
      boxes.push(cardBox);
    }
    // no two cards overlap
    for (let a = 0; a < boxes.length; a++) {
      for (let b = a + 1; b < boxes.length; b++) {
        const A = boxes[a];
        const B = boxes[b];
        const overlap = A.x < B.x + B.width - 1 && B.x < A.x + A.width - 1 && A.y < B.y + B.height - 1 && B.y < A.y + A.height - 1;
        expect(overlap).toBeFalsy();
      }
    }
    if (width >= 2000) {
      // wide screens are used: the grid spans (nearly) the whole window
      const grid = (await page.locator(".character-grid").boundingBox())!;
      expect(grid.width).toBeGreaterThan(width * 0.9);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  });
}

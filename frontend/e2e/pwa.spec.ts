import { type CDPSession, expect, type Page, test } from "@playwright/test";
import { mockApi } from "./mock-api";

// The installable web app: manifest, service worker (offline shell) and the phone-friendly viewer.
// Runs against the production build, where main.tsx registers public/sw.js.

const item = (id: number) => ({
  id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png",
});

// A portrait "picture" with real dimensions, so zooming has something to scale.
const PICTURE = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="1200"><rect width="800" height="1200" fill="#345"/></svg>`;

/** Six pictures in the library, each with a detail record and an 800x1200 preview. */
async function library(page: Page) {
  const state = await mockApi(page);
  await page.route("**/thumbs/**", (route) => route.fulfill({ contentType: "image/svg+xml", body: PICTURE }));
  await page.route(/\/api\/images\/\d+\?/, (route) => {
    const id = Number(new URL(route.request().url()).pathname.split("/").pop());
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        ...item(id), tags: { character: [{ id: 7, name: "rem_(re:zero)", source: null }] }, suggested_tags: {}, detections: [], collections: [], similar: [], versions: [], exif: {},
        paths: [{ path: `/library/art/${id}.png`, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
        tag_model: null, detect_model: null,
      }),
    });
  });
  return state;
}

const controlled = (page: Page) => page.waitForFunction(() => navigator.serviceWorker.controller !== null);

/** Width and height from a PNG's IHDR chunk. */
const pngSize = (png: Buffer) => ({ width: png.readUInt32BE(16), height: png.readUInt32BE(20) });

test("the manifest and icons describe an installable app", async ({ page }) => {
  const res = await page.request.get("/manifest.webmanifest");
  expect(res.ok()).toBe(true);
  expect(res.headers()["content-type"]).toContain("application/manifest+json");
  const manifest = await res.json();
  expect(manifest).toMatchObject({
    name: "Artwork Board",
    short_name: "Artwork",
    start_url: "./",
    scope: "./",
    display: "standalone",
    background_color: "#10131b",
    theme_color: "#10131b",
  });
  for (const purpose of ["any", "maskable"]) {
    for (const size of [192, 512]) {
      const icon = (manifest.icons as Array<{ src: string; sizes: string; type: string; purpose: string }>).find(
        (i) => i.purpose === purpose && i.sizes === `${size}x${size}`,
      );
      expect(icon, `${purpose} ${size}px icon`).toBeTruthy();
      expect(icon!.type).toBe("image/png");
      const png = await page.request.get(icon!.src);
      expect(png.headers()["content-type"]).toBe("image/png");
      expect(pngSize(await png.body())).toEqual({ width: size, height: size });
    }
  }

  await mockApi(page);
  await page.goto("/");
  await expect(page.locator('link[rel="manifest"]')).toHaveAttribute("href", "./manifest.webmanifest");
  await expect(page.locator('meta[name="theme-color"]')).toHaveAttribute("content", "#10131b");
  const touchIcon = await page.locator('link[rel="apple-touch-icon"]').getAttribute("href");
  expect(pngSize(await (await page.request.get(touchIcon!)).body())).toEqual({ width: 180, height: 180 });
});

test("the service worker registers, controls the page and never caches library content", async ({ page }) => {
  await library(page);
  await page.goto("/#/library");
  await expect(page.locator(".art-card")).toHaveCount(6);
  const registration = await page.evaluate(async () => {
    const reg = await navigator.serviceWorker.ready;
    return { scope: reg.scope, script: reg.active?.scriptURL ?? "" };
  });
  const root = new URL("./", page.url()).href; // the scope is the folder the app is served from
  expect(registration.scope).toBe(root);
  expect(registration.script.startsWith(`${root}sw.js?v=`)).toBe(true);
  expect(registration.script).toMatch(/\/sw\.js\?v=index-[\w-]+$/);
  await controlled(page);

  // browse a little with the worker in control, then look at what it cached
  await page.locator(".art-card").first().click();
  await expect(page.getByRole("dialog", { name: "Image 1" }).locator(".detail-image")).toBeVisible();
  const cached = await page.evaluate(async () => {
    const out: Record<string, string[]> = {};
    for (const name of await caches.keys()) {
      out[name] = (await (await caches.open(name)).keys()).map((r) => new URL(r.url).pathname);
    }
    return out;
  });
  const names = Object.keys(cached);
  expect(names.some((n) => /^artwork-board-shell-v1-index-/.test(n))).toBe(true);
  expect(names.some((n) => /^artwork-board-assets-v1-index-/.test(n))).toBe(true);
  const urls = Object.values(cached).flat();
  expect(urls).toEqual(expect.arrayContaining(["/", "/index.html"]));
  expect(urls.some((u) => /^\/assets\/index-.+\.js$/.test(u))).toBe(true);
  expect(urls.filter((u) => /^\/(api|thumbs)\//.test(u))).toEqual([]);

  const sw = await page.request.get("/sw.js");
  expect(sw.headers()["content-type"]).toContain("javascript");
});

test("Chrome finds the app installable", async ({ page }) => {
  await mockApi(page);
  await page.goto("/");
  await controlled(page);
  const cdp = await page.context().newCDPSession(page);
  const { errors } = await cdp.send("Page.getAppManifest");
  expect(errors).toEqual([]);
  const { installabilityErrors } = await cdp.send("Page.getInstallabilityErrors");
  expect(installabilityErrors).toEqual([]);
});

test("with the network off, a reload still opens the app shell", async ({ page, context }) => {
  await library(page);
  await page.goto("/#/library");
  await expect(page.locator(".art-card")).toHaveCount(6);
  await controlled(page);

  await context.setOffline(true);
  const response = await page.reload();
  expect(response?.fromServiceWorker()).toBe(true);
  // React ran from the cached bundle: the page is the board, not the browser's offline error
  await expect(page.locator("#root > *").first()).toBeVisible();
  await expect(page).toHaveTitle("Artwork Hosting Board");
  await context.setOffline(false);
});

test("Back closes the viewer without leaving the page; next/previous keep one history entry", async ({ page }) => {
  await library(page);
  await page.goto("/#/tags");
  await page.goto("/#/library");
  await expect(page.locator(".art-card")).toHaveCount(6);

  await page.locator(".art-card").nth(1).click();
  await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("dialog", { name: "Image 4" })).toBeVisible();

  await page.goBack();
  await expect(page.locator(".detail-modal")).toHaveCount(0);
  expect(page.url()).toMatch(/#\/library$/);
  await expect(page.locator(".art-card")).toHaveCount(6);

  // closing with ✕ removes the viewer's entry again: the next Back goes to the previous page
  await page.locator(".art-card").first().click();
  await expect(page.getByRole("dialog", { name: "Image 1" })).toBeVisible();
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.locator(".detail-modal")).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => (history.state as { artworkViewer?: string } | null)?.artworkViewer)).toBeUndefined();
  await page.goBack();
  await expect(page).toHaveURL(/#\/tags$/);
});

test("a tag link in the viewer replaces the viewer's history entry", async ({ page }) => {
  await library(page);
  await page.goto("/#/tags");
  await page.goto("/#/library");
  await page.locator(".art-card").nth(1).click();
  await page.getByRole("dialog", { name: "Image 2" }).getByRole("link", { name: "rem (re:zero)" }).click();
  await expect(page.locator(".detail-modal")).toHaveCount(0);
  await expect(page).toHaveURL(/#\/library\?q=character%3Arem_%28re%3Azero%29$/);

  await page.goBack(); // the page that was under the viewer, not a dead step on the closed viewer
  await expect(page).toHaveURL(/#\/library$/);
  await page.goBack();
  await expect(page).toHaveURL(/#\/tags$/);
});

test.describe("on a phone", () => {
  test.use({ viewport: { width: 412, height: 860 }, hasTouch: true, isMobile: true });

  const touch = (cdp: CDPSession, type: "touchStart" | "touchMove" | "touchEnd", points: Array<[number, number]>) =>
    cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points.map(([x, y]) => ({ x, y })) });

  async function swipe(cdp: CDPSession, from: [number, number], to: [number, number]) {
    await touch(cdp, "touchStart", [from]);
    for (let i = 1; i <= 8; i++) {
      await touch(cdp, "touchMove", [[from[0] + ((to[0] - from[0]) * i) / 8, from[1] + ((to[1] - from[1]) * i) / 8]]);
    }
    await touch(cdp, "touchEnd", []);
  }

  async function openViewer(page: Page, index: number) {
    await library(page);
    await page.goto("/#/library");
    await page.locator(".art-card").nth(index).click();
    const picture = page.locator(".detail-image-wrap .detail-image");
    await expect(picture).toBeVisible();
    const box = (await page.locator(".detail-image-wrap").boundingBox())!;
    return { cdp: await page.context().newCDPSession(page), box, frame: page.locator(".img-frame") };
  }

  test("swiping moves to the next and previous picture", async ({ page }) => {
    const { cdp, box } = await openViewer(page, 1);
    await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();
    const y = box.y + box.height / 2;

    await swipe(cdp, [box.x + box.width * 0.85, y], [box.x + box.width * 0.15, y]);
    await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible();
    await expect(page.locator(".detail-image-wrap .detail-image")).toBeVisible();

    await swipe(cdp, [box.x + box.width * 0.15, y], [box.x + box.width * 0.85, y]);
    await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();

    // a short drag is not a swipe: the picture springs back
    await expect(page.locator(".detail-image-wrap .detail-image")).toBeVisible();
    await swipe(cdp, [box.x + box.width * 0.5, y], [box.x + box.width * 0.45, y]);
    await expect(page.getByRole("dialog", { name: "Image 2" })).toBeVisible();
    await expect.poll(() => page.locator(".img-frame").evaluate((el) => (el as HTMLElement).style.transform)).toBe("");
  });

  test("double-tap and pinch zoom; while zoomed a drag pans instead of changing picture", async ({ page }) => {
    const { cdp, frame } = await openViewer(page, 2);
    const picture = (await frame.boundingBox())!;
    const cx = picture.x + picture.width / 2;
    const cy = picture.y + picture.height / 2;
    const scale = () => frame.evaluate((el) => new DOMMatrix(getComputedStyle(el).transform).a);

    for (let i = 0; i < 2; i++) {
      await touch(cdp, "touchStart", [[cx, cy]]);
      await touch(cdp, "touchEnd", []);
    }
    await expect.poll(scale).toBeCloseTo(2.5);
    await expect(page.locator(".detail-image-wrap")).toHaveClass(/zoomed/);

    await swipe(cdp, [cx + 100, cy], [cx - 100, cy]);
    await expect(page.getByRole("dialog", { name: "Image 3" })).toBeVisible(); // still the same picture
    await expect.poll(scale).toBeCloseTo(2.5);

    for (let i = 0; i < 2; i++) {
      await touch(cdp, "touchStart", [[cx, cy]]);
      await touch(cdp, "touchEnd", []);
    }
    await expect.poll(scale).toBeCloseTo(1);
    await expect(page.locator(".detail-image-wrap")).not.toHaveClass(/zoomed/);

    // pinch: two fingers moving apart
    await touch(cdp, "touchStart", [[cx - 30, cy], [cx + 30, cy]]);
    for (let i = 1; i <= 6; i++) await touch(cdp, "touchMove", [[cx - 30 - i * 15, cy], [cx + 30 + i * 15, cy]]);
    await touch(cdp, "touchEnd", []);
    await expect.poll(scale).toBeGreaterThan(2);
    await expect(page.locator(".detail-image-wrap")).toHaveClass(/zoomed/);
  });
});

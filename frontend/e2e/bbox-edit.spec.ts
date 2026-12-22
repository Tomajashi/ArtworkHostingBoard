import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

async function imageWithBox(page: Page, state: MockState) {
  let det = {
    id: 10,
    image_id: 1,
    x: 0.2,
    y: 0.2,
    w: 0.3,
    h: 0.3,
    status: "confirmed",
    source: "cluster",
    confidence: 0.95,
    detector: "yolo",
    detector_score: 0.98,
    character_tag_id: 7,
    character: "alice",
    weak_label: null,
    cluster_id: 1,
    has_embedding: true,
  };
  const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/thumbs/1/**", (route) =>
    route.fulfill({
      status: 200,
      contentType: "image/svg+xml",
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><rect width="400" height="400" fill="#222"/></svg>',
    }),
  );
  await page.route(/\/api\/images\/1\?/, (route) =>
    route.fulfill(
      json({
        id: 1,
        path: "/library/art/1.png",
        width: 800,
        height: 800,
        rating: "general",
        favorite: false,
        person_count: 1,
        dup_group: null,
        missing: false,
        size_bytes: 1000,
        format: "png",
        tags: {},
        suggested_tags: {},
        detections: [det],
        collections: [],
        similar: [],
        versions: [],
        exif: {},
        paths: [{ path: "/library/art/1.png", client_path: null, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
        tag_model: "wd14",
        detect_model: "yolo",
      }),
    ),
  );
  await page.route(/\/api\/images\/1\/detections$/, (route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>;
    state.calls.push({ method: "POST", path: "/api/images/1/detections", body });
    return route.fulfill(json({ detection: { ...det, id: 11, ...body }, embed_job: 1 }, 201));
  });
  await page.route(/\/api\/detections\/10$/, (route) => {
    const body = route.request().postDataJSON() as { x: number; y: number; w: number; h: number };
    state.calls.push({ method: "PATCH", path: "/api/detections/10", body });
    det = { ...det, ...body };
    return route.fulfill(json({ detection: det }));
  });
}

test("drawing a new character box always shows the character input popover and allows adjusting before save", async ({ page }) => {
  const state = await mockApi(page);
  await imageWithBox(page, state);
  await page.goto("/#/library");
  await page.getByTestId("art-card").first().click();

  const img = page.locator(".img-frame");
  await expect(img).toBeVisible();
  await page.getByRole("button", { name: "＋ Add missing character" }).click();

  const frameBox = (await img.boundingBox())!;
  await page.mouse.move(frameBox.x + frameBox.width * 0.1, frameBox.y + frameBox.height * 0.1);
  await page.mouse.down();
  await page.mouse.move(frameBox.x + frameBox.width * 0.35, frameBox.y + frameBox.height * 0.35, { steps: 4 });
  await page.mouse.up();

  // Popover and character input must appear immediately after releasing the mouse
  const popover = page.getByTestId("new-box-popover");
  await expect(popover).toBeVisible();
  const input = popover.getByRole("combobox", { name: "character name (optional)" });
  await expect(input).toBeVisible();

  // Resize the draft box using its bottom-right handle before saving
  const se = page.getByTestId("draft-handle-se");
  const seBox = (await se.boundingBox())!;
  await page.mouse.move(seBox.x + seBox.width / 2, seBox.y + seBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(seBox.x + seBox.width / 2 + frameBox.width * 0.1, seBox.y + seBox.height / 2 + frameBox.height * 0.1, { steps: 3 });
  await page.mouse.up();

  await input.fill("Rem");
  await popover.getByRole("button", { name: "Save box" }).click();

  await expect(page.getByRole("status")).toContainText("Added Rem.");
  const created = state.calls.find((c) => c.path === "/api/images/1/detections")?.body as {
    x: number; y: number; w: number; h: number; name: string;
  };
  expect(created.name).toBe("Rem");
  expect(created.w).toBeGreaterThan(0.3);
  expect(created.h).toBeGreaterThan(0.3);
});

test("an active character box can be dragged to move and resized with its handles", async ({ page }) => {
  const state = await mockApi(page);
  await imageWithBox(page, state);
  await page.goto("/#/library");
  await page.getByTestId("art-card").first().click();

  const img = page.locator(".img-frame");
  const frameBox = (await img.boundingBox())!;
  const box = page.getByTestId("bbox-10");
  await expect(box).toBeVisible();

  // Click to select the box -> resize handles appear
  await box.click();
  await expect(page.getByTestId("bbox-handle-se")).toBeVisible();

  // Drag the box body right and down to move it
  const before = (await box.boundingBox())!;
  await page.mouse.move(before.x + before.width / 2, before.y + before.height / 2);
  await page.mouse.down();
  await page.mouse.move(before.x + before.width / 2 + frameBox.width * 0.15, before.y + before.height / 2 + frameBox.height * 0.1, { steps: 4 });
  await page.mouse.up();

  await expect.poll(() => state.calls.filter((c) => c.method === "PATCH" && c.path === "/api/detections/10").length).toBe(1);
  const moved = state.calls.find((c) => c.method === "PATCH" && c.path === "/api/detections/10")!.body as {
    x: number; y: number; w: number; h: number;
  };
  expect(moved.x).toBeGreaterThan(0.3);
  expect(moved.y).toBeGreaterThan(0.25);
  expect(moved.w).toBeCloseTo(0.3, 2);
  expect(moved.h).toBeCloseTo(0.3, 2);

  // Drag the bottom-right handle to resize the box larger
  const se = page.getByTestId("bbox-handle-se");
  const seBox = (await se.boundingBox())!;
  await page.mouse.move(seBox.x + seBox.width / 2, seBox.y + seBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(seBox.x + seBox.width / 2 + frameBox.width * 0.1, seBox.y + seBox.height / 2 + frameBox.height * 0.12, { steps: 4 });
  await page.mouse.up();

  await expect.poll(() => state.calls.filter((c) => c.method === "PATCH" && c.path === "/api/detections/10").length).toBe(2);
  const resized = state.calls.filter((c) => c.method === "PATCH" && c.path === "/api/detections/10")[1].body as {
    x: number; y: number; w: number; h: number;
  };
  expect(resized.w).toBeGreaterThan(0.38);
  expect(resized.h).toBeGreaterThan(0.4);
});

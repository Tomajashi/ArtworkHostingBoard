import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const ON = { enabled: true, allow_delete: true, library_writable: true, trash_dir: ".artwork-board-trash", reason: null };

const suggestion = (id: number, imageId: number, confidence: number) => ({
  detection: {
    id, image_id: imageId, x: 0, y: 0, w: 10, h: 10, status: "suggested", source: "auto", confidence,
    detector: "yolo", detector_score: 0.9, character_tag_id: 7, character: "rem_(re:zero)", weak_label: null,
    cluster_id: null, has_embedding: true,
  },
  image: {
    id: imageId, path: `/library/art/${imageId}.png`, width: 800, height: 1200, rating: "general", favorite: false,
    person_count: 1, dup_group: null, missing: false, size_bytes: 1000, format: "png",
  },
  cluster: null,
  candidates: [],
});

/** Four suggestions on three pictures (picture 2 has two people); decisions answer slowly. */
async function reviewQueue(page: Page, state: MockState) {
  let items = [suggestion(11, 1, 0.5), suggestion(12, 2, 0.55), suggestion(13, 2, 0.6), suggestion(14, 3, 0.7)];
  const flight = { now: 0, most: 0 };
  await page.route(/\/api\/inbox\?/, (route) => {
    const url = new URL(route.request().url());
    state.calls.push({ method: "GET", path: url.pathname + url.search, body: null });
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ total: items.length, offset: 0, items }) });
  });
  await page.route("**/api/delete/status", (route) => route.fulfill({ contentType: "application/json", body: JSON.stringify(ON) }));
  await page.route(/\/api\/detections\/\d+\/decision$/, async (route) => {
    const id = Number(route.request().url().split("/").at(-2));
    state.calls.push({ method: "POST", path: `/api/detections/${id}/decision`, body: route.request().postDataJSON() });
    flight.most = Math.max(flight.most, ++flight.now);
    await new Promise((done) => setTimeout(done, 400)); // a big character's centroid
    items = items.filter((i) => i.detection.id !== id);
    flight.now--;
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ detection: { id } }) });
  });
  await page.route("**/api/images/delete", (route) => {
    const body = route.request().postDataJSON() as { image_ids: number[] };
    state.calls.push({ method: "POST", path: "/api/images/delete", body });
    items = items.filter((i) => !body.image_ids.includes(i.detection.image_id));
    return route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ requested: 1, trashed_files: 1, trashed_images: 1, deleted_files: 0, removed_images: 0, errors: [] }),
    });
  });
  return flight;
}

const listLoads = (state: MockState) => state.calls.filter((c) => c.path.startsWith("/api/inbox?status=review")).length;

test("review answers take the card away at once and reach the server in click order", async ({ page }) => {
  const state = await mockApi(page);
  const flight = await reviewQueue(page, state);
  await page.goto("/#/characters/review");
  const cards = page.getByTestId("review-card");
  await expect(cards).toHaveCount(4);
  const loads = listLoads(state);

  await cards.nth(0).getByRole("button", { name: "✓ Yes" }).click();
  await expect(cards).toHaveCount(3); // before the slow server has answered
  await cards.nth(0).getByRole("button", { name: "✕" }).click();
  await cards.nth(0).getByRole("button", { name: "No" }).click();
  await expect(cards).toHaveCount(1);

  const decisions = () => state.calls.filter((c) => c.path.endsWith("/decision"));
  await expect.poll(() => decisions().length).toBe(3);
  expect(decisions().map((c) => [c.path, c.body])).toEqual([
    ["/api/detections/11/decision", { action: "accept" }],
    ["/api/detections/12/decision", { action: "reject" }],
    ["/api/detections/13/decision", { action: "undo" }],
  ]);
  expect(flight.most).toBe(1); // one at a time: they share clusters
  await expect.poll(() => listLoads(state), { timeout: 5000 }).toBe(loads + 1); // one refresh, after the last
  await expect(cards).toHaveCount(1);
  await expect(cards.first()).toContainText("match 70%");
});

test("the review card's delete button trashes the picture and drops all its cards", async ({ page }) => {
  const state = await mockApi(page);
  await reviewQueue(page, state);
  await page.goto("/#/characters/review");
  const cards = page.getByTestId("review-card");
  await expect(cards).toHaveCount(4);

  await cards.nth(1).getByRole("button", { name: "Delete" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete artwork" });
  await expect(dialog).toContainText("Delete this artwork?");
  await dialog.getByRole("button", { name: "Move 1 to trash" }).click();

  await expect(page.getByRole("status")).toContainText("Moved 1 artwork(s) to the NAS trash");
  expect(state.calls.find((c) => c.path === "/api/images/delete")?.body).toEqual({ image_ids: [2], permanent: false, confirm: false });
  await expect(dialog).toBeHidden();
  await expect(cards).toHaveCount(2); // both people in picture 2 are gone
  expect(state.calls.some((c) => c.path.endsWith("/decision"))).toBeFalsy();
});

test("Re-check matches the queue again, waits for the job, then refreshes and says what changed", async ({ page }) => {
  const state = await mockApi(page);
  let items = [suggestion(11, 1, 0.5), suggestion(12, 2, 0.55), suggestion(13, 2, 0.6), suggestion(14, 3, 0.7)];
  await page.route(/\/api\/inbox\?/, (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ total: items.length, offset: 0, items }) }),
  );
  let polls = 0;
  await page.route("**/api/inbox/recheck", (route) => {
    state.calls.push({ method: "POST", path: "/api/inbox/recheck", body: null });
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ job_id: 77, suggested: items.length }) });
  });
  await page.route("**/api/jobs/77", (route) => {
    polls++;
    const status = polls === 1 ? "pending" : polls === 2 ? "running" : "done";
    // the pass confirmed the two most certain suggestions; they leave the queue
    if (status === "done") items = items.filter((i) => i.detection.confidence < 0.6);
    return route.fulfill({ contentType: "application/json", body: JSON.stringify({ id: 77, type: "assign", status, error: null }) });
  });

  await page.goto("/#/characters/review");
  await expect(page.getByTestId("review-card")).toHaveCount(4);
  const button = page.getByRole("button", { name: "↻ Re-check" });
  await button.click();
  await expect(page.getByRole("button", { name: /Queued…|Re-checking…/ })).toBeDisabled();
  await expect(page.getByRole("status")).toContainText("Re-checked: 2 left the queue (now certain, or no longer a match); 2 still need review.");
  await expect(page.getByTestId("review-card")).toHaveCount(2);
  await expect(button).toBeEnabled();
  expect(state.calls.filter((c) => c.path === "/api/inbox/recheck")).toHaveLength(1);
});

test("Re-check explains when there is no character to match against", async ({ page }) => {
  await mockApi(page);
  await page.route(/\/api\/inbox\?/, (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ total: 0, offset: 0, items: [] }) }),
  );
  await page.route("**/api/inbox/recheck", (route) =>
    route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Name a character first; there is nothing to match against." }) }),
  );
  await page.goto("/#/characters/review");
  await page.getByRole("button", { name: "↻ Re-check" }).click();
  await expect(page.getByRole("status")).toContainText("Name a character first");
  await expect(page.getByRole("button", { name: "↻ Re-check" })).toBeEnabled();
});

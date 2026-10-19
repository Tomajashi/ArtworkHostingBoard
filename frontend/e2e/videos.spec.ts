import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";
import { mockApi } from "./mock-api";

// 3 s VP9 clip, 8 fps, a keyframe every second (generated with write_video() from
// backend/tests/test_videos.py). VP9, not H.264: Playwright's Chromium has no H.264 decoder.
const CLIP = readFileSync(new URL("./fixtures/clip.webm", import.meta.url));

const picture = (id: number) => ({
  id, path: `/library/art/${id}.png`, width: 800, height: 1200, rating: "general", favorite: false,
  person_count: 0, dup_group: null, missing: false, size_bytes: 1000, format: "png", media_kind: "image",
});
const video = {
  ...picture(5), path: "/videos/Season 1/ep01.mp4", width: 160, height: 96, format: "mp4",
  media_kind: "video", duration_ms: 83_000, person_count: 2,
};
const detection = (id: number, frame_ms: number, character: string | null) => ({
  id, image_id: 5, x: 0.1, y: 0.1, w: 0.4, h: 0.8, status: character ? "confirmed" : "unassigned", source: null,
  confidence: null, detector: "fake", detector_score: 0.9, character_tag_id: null, character, weak_label: null,
  cluster_id: null, has_embedding: true, frame_ms,
});

async function videoLibrary(page: Page, { playable = true } = {}) {
  await page.route("**/api/search?**", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({ items: [video, picture(1)], total: 2, next_cursor: null, parsed_warnings: [], seed: null, limit: 90 }),
    }),
  );
  await page.route(/\/api\/images\/5\?/, (route) =>
    route.fulfill({
      contentType: "application/json",
      body: JSON.stringify({
        ...video, tags: {}, suggested_tags: {}, collections: [], similar: [], versions: [], exif: {}, tag_model: null,
        detect_model: null,
        detections: [detection(31, 2000, null), detection(30, 1000, "rem_(re:zero)"), detection(32, 2000, null)],
        paths: [{ path: video.path, client_path: null, flag: "ok", size_bytes: 1000, mtime: 1, error: null }],
      }),
    }),
  );
  await page.route("**/api/images/5/file**", (route) =>
    playable
      ? route.fulfill({ status: 200, contentType: "video/webm", body: CLIP, headers: { "Accept-Ranges": "bytes" } })
      : route.fulfill({ status: 200, contentType: "video/x-matroska", body: Buffer.from("not a video") }),
  );
}

test("videos show a play badge with their length in the grid", async ({ page }) => {
  await mockApi(page);
  await videoLibrary(page);
  await page.goto("/#/library");
  const cards = page.locator(".art-card");
  await expect(cards).toHaveCount(2);
  await expect(cards.first().locator(".video-badge")).toHaveText("▶ 1:23");
  await expect(cards.nth(1).locator(".video-badge")).toHaveCount(0);
});

test("a video plays in the detail view and the people strip jumps to each scene", async ({ page }) => {
  await mockApi(page);
  await videoLibrary(page);
  await page.goto("/#/library");
  await page.locator(".art-card").first().click();
  const dialog = page.getByRole("dialog", { name: "Image 5" });
  await expect(dialog).toContainText("160 × 96 · 1:23");
  const player = dialog.locator("video.detail-video");
  await expect(player).toHaveAttribute("src", "api/images/5/file");
  await expect.poll(() => player.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);

  const strip = dialog.getByTestId("video-people");
  await expect(strip).toContainText("3 people found in 2 scenes");
  const people = strip.locator(".video-person");
  await expect(people).toHaveText(["0:01 · rem (re:zero)", "0:02 · ?", "0:02 · ?"]);  // in time order
  await people.nth(1).click();
  await expect.poll(() => player.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(2, 1);
  await expect(people.nth(1)).toHaveClass(/active/);
});

test("a format the browser cannot play offers the download instead", async ({ page }) => {
  await mockApi(page);
  await videoLibrary(page, { playable: false });
  await page.goto("/#/library");
  await page.locator(".art-card").first().click();
  const dialog = page.getByRole("dialog", { name: "Image 5" });
  await expect(dialog).toContainText("This browser cannot play this video's format (mp4).");
  await expect(dialog.getByRole("link", { name: "Download it" })).toHaveAttribute("href", "api/images/5/file?download=true");
});

test("settings show the video library, or how to add one", async ({ page }) => {
  await mockApi(page);
  const location = {
    current: { source: "bind", url: "./library", mounted_at: "/library", library_mode: "ro", readable: true, writable: false,
      nas_host: "", smb_share: "", smb_version: "3.0", smb_username: "", nfs_export: "", nfs_version: "4.1", library_host_path: "./library" },
    pending: null, changes: {}, apply: { windows: "w", linux: "l" }, smb_versions: [], nfs_versions: [], scan_folders: [],
    client_root: "", client_root_is_default: true, base_path: "",
    videos: {
      enabled: true, mounted_at: "/videos", source: "smb://nas/media/anime", readable: true, count: 1234, sample_frames: 8,
      client_root: "\\\\nas\\media\\anime", client_root_is_default: true,
    },
  };
  let videos = location.videos;
  await page.route(/\/api\/library\/location/, (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ ...location, videos }) }),
  );
  await page.route("**/api/library/folders**", (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ under: "", parent: null, folders: [], truncated: false }) }),
  );
  await page.route("**/api/settings", (route) =>
    route.fulfill({ contentType: "application/json", body: JSON.stringify({ values: {}, overrides: {}, defaults: {}, schema: [] }) }),
  );
  await page.goto("/#/settings");
  const section = page.getByTestId("video-library");
  await expect(section).toContainText("smb://nas/media/anime");
  await expect(section).toContainText("1,234 video(s)");
  await expect(section).toContainText("from 8 frames each");
  await expect(section.getByLabel("Video library path on my PC")).toHaveAttribute("placeholder", "\\\\nas\\media\\anime (from the share)");

  videos = { ...videos, enabled: false, count: 0 };
  await page.reload();
  await expect(page.getByTestId("video-library")).toContainText("No video library is mounted");
});

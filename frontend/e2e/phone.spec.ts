import { expect, type Page, test } from "@playwright/test";
import { mockApi, type MockState } from "./mock-api";

const FINGERPRINT = Array.from({ length: 32 }, (_, i) => (i * 7 + 16).toString(16).toUpperCase().padStart(2, "0")).join(":");
const BASE = { enabled: true, port: 8443, addresses: [] as string[], names: ["localhost", "127.0.0.1"], expires: "2027-12-01T00:00:00+00:00", fingerprint: FINGERPRINT, openssl: true };
const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

async function phoneApi(page: Page, state: MockState, start = BASE) {
  let current = { ...start };
  await page.route("**/api/phone", (route) => route.fulfill(json(current)));
  await page.route("**/api/phone/addresses", (route) => {
    const body = route.request().postDataJSON() as { addresses: string[] };
    state.calls.push({ method: "PUT", path: "/api/phone/addresses", body });
    if (body.addresses.includes("bad_host!")) return route.fulfill(json({ detail: "'bad_host!' is not a host name or an IP address" }, 422));
    current = { ...current, addresses: body.addresses, names: [...body.addresses, "localhost", "127.0.0.1"] };
    return route.fulfill(json(current));
  });
  await page.route("**/api/settings", (route) => route.fulfill(json({ values: {}, overrides: {}, defaults: {}, schema: [] })));
}

test("Phone app: enter the phone's address, then get the certificate and the HTTPS link as QR codes", async ({ page }) => {
  const state = await mockApi(page);
  await phoneApi(page, state);
  await page.goto("/#/settings");
  const panel = page.getByTestId("phone-panel");
  await expect(panel.getByRole("heading", { name: "Phone app" })).toBeVisible();
  // opened as 127.0.0.1: the phone can't use that, so nothing is suggested and the steps wait
  await expect(panel.getByLabel("Addresses the phone uses")).toHaveValue("");
  await expect(panel).toContainText("which the phone can't use");
  await expect(panel.getByRole("img", { name: /QR code/ })).toHaveCount(0);

  await panel.getByLabel("Addresses the phone uses").fill("bad_host!");
  await panel.getByRole("button", { name: "Make certificate" }).click();
  await expect(page.getByRole("status")).toContainText("is not a host name");

  await panel.getByLabel("Addresses the phone uses").fill("192.168.1.20, truenas.local");
  await panel.getByRole("button", { name: "Make certificate" }).click();
  await expect(page.getByRole("status")).toContainText("The certificate now covers 192.168.1.20, truenas.local");
  expect(state.calls.filter((c) => c.path === "/api/phone/addresses").at(-1)?.body).toEqual({ addresses: ["192.168.1.20", "truenas.local"] });

  await expect(panel.getByRole("img", { name: "QR code: download the certificate" })).toBeVisible();
  await expect(panel.getByRole("img", { name: "QR code: open the board over HTTPS" })).toBeVisible();
  const download = panel.getByRole("link", { name: "Download certificate" });
  await expect(download).toHaveAttribute("href", "http://192.168.1.20:4173/api/phone/ca.crt");
  await expect(panel.getByRole("link", { name: "https://192.168.1.20:8443/" })).toBeVisible();
  await expect(panel).toContainText(`it should end in ${FINGERPRINT.slice(-11)}`);
  await expect(panel.getByRole("button", { name: "Update certificate" })).toBeVisible();
});

test("Phone app says why HTTPS is unavailable", async ({ page }) => {
  const state = await mockApi(page);
  await phoneApi(page, state, { ...BASE, enabled: false, openssl: false });
  await page.goto("/#/settings");
  await expect(page.getByTestId("phone-panel")).toContainText("the openssl command is missing");
});

test("the Phone app panel fits a phone screen", async ({ page }) => {
  const state = await mockApi(page);
  await phoneApi(page, state, { ...BASE, addresses: ["192.168.1.20"], names: ["192.168.1.20", "localhost", "127.0.0.1"] });
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/#/settings");
  const panel = page.getByTestId("phone-panel");
  await expect(panel.getByRole("img", { name: "QR code: open the board over HTTPS" })).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});

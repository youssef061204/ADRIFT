import { readFileSync } from "node:fs";
import { test, expect } from "@playwright/test";

const hour = (n: number) => new Date(Date.UTC(2030, 0, 1) + n * 3600_000).toISOString().slice(0, 16).replace("T", " ");
const buoy = {
  id: "4400002", origin: "2030-01-02T23:00:00Z", lat: 40, lon: -50,
  history: Array.from({ length: 48 }, (_, i) => [(i - 47) * 0.9, (i - 47) * 0.2]),
};
test.beforeEach(async ({ page }) => {
  await page.route("https://raw.githubusercontent.com/**", (route) =>
    route.fulfill({
      json: route.request().url().endsWith("summary.json")
        ? { days: [{ date: "2030-01-02", issued_at: "2030-01-03T00:00:00Z" }, { date: "2030-01-03", status: "due" }] }
        : { buoys: [buoy] },
    }),
  );
});

test("plans a route for a live buoy and saves it as GPX", async ({ page }) => {
  await page.goto("/recover.html");
  await expect(page.getByText("Chance of coming within sight")).toBeVisible();
  await expect(page.getByText("There isn’t an hourly track")).toHaveCount(0);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: /GPX/ }).click();
  const text = readFileSync(await (await download).path(), "utf8");
  const stops = [...text.matchAll(/<rtept lat="([-\d.]+)" lon="([-\d.]+)"><time>([^<]+)/g)];
  expect(stops.length).toBe(await page.locator("section table").first().locator("tbody tr").count());
  // It drifts east, so the search starts east of the last position, before the forecast ends.
  expect(Number(stops[0][2])).toBeGreaterThan(-50);
  expect(Date.parse(stops.at(-1)![3])).toBeLessThanOrEqual(Date.parse("2030-01-04T11:00:00Z"));
});

test("works from two pasted positions and says it is less sure", async ({ page }) => {
  await page.goto("/recover.html");
  await expect(page.getByText("Chance of coming within sight")).toBeVisible();
  const box = page.getByLabel("Time (UTC), latitude, longitude");
  await box.fill(`time,lat,lon\n${hour(0)}, 43.10, -60.20\n${hour(5)}, 43.12, -60.10`);
  await page.getByLabel("Boat’s position").fill("43.0, -60.1");
  await page.getByLabel("Leaves (UTC)").fill("2030-01-01T08:00");
  await expect(page.getByText("There isn’t an hourly track")).toBeVisible();
  await box.fill(`${hour(0)}, 43.10, -60.20\nsoon, 43, -60`);
  await expect(page.getByRole("alert")).toContainText("Line 2");
  await box.fill(`${hour(0)}, 43.10, -60.20\n${hour(1)}, 45.12, -60.10`);
  await expect(page.getByRole("alert")).toContainText("jumps");
});

test("says so when the forecast ends before the search would", async ({ page }) => {
  await page.goto("/recover.html");
  await expect(page.getByText("Chance of coming within sight")).toBeVisible();
  await page.getByLabel("Leaves (UTC)").fill("2030-01-04T09:00");
  await expect(page.getByRole("alert")).toContainText("Leave sooner");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
});

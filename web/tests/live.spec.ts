import { test, expect, type Page } from "@playwright/test";

// Invented numbers. They exercise the page and are never published.
const steps = Array.from({ length: 36 }, (_, i) => i + 1);
const forecast = {
  date: "2030-01-01",
  issued_at: "2030-01-01T09:17:00Z",
  scored_after: "2030-01-01T10:17:00Z",
  buoys: ["1300001", "4400002"].map((id) => ({
    id, origin: "2030-01-01T07:00:00Z", lat: 30, lon: -40,
    history: Array.from({ length: 48 }, (_, i) => [(i - 47) * 0.9, Math.sin(i / 6) * 3 - Math.sin(47 / 6) * 3]),
    tcn: steps.map((h) => [h * 0.8, h * 0.3]),
    tcn_sd: steps.map((h) => [h * 0.2, h * 0.15]),
    velocity: [0.9, 0.1],
  })),
};
const pool = (tcn: number, velocity: number) => ({
  forecasts: 2, hours: 60, buoys: 2, tcn: { ade: tcn, coverage: 0.88 }, velocity: { ade: velocity, coverage: 0.9 },
  difference: { mean: tcn - velocity, low: -2, high: 0.4 },
});
const day = (n: number) => {
  const date = `2030-01-${String(n).padStart(2, "0")}`;
  if (n === 5) return { date, status: "missed" };
  const base = { date, issued_at: `${date}T09:17:00Z`, buoys: 2, sha256: "ab".repeat(32) };
  if (n > 9) return { ...base, status: "pending" };
  return { ...base, status: "scored", unscored: 0, score: pool(6 + (n % 3), 7 + (n % 4)), rolling7: pool(7 + Math.sin(n) / 2, 8.5 + Math.cos(n) / 2) };
};
const summary = (days: object[], scored: boolean) => ({
  updated_at: "2030-01-12T09:20:00Z", first: "2030-01-01", published: days.length - 1, scored: 8, missed: 1,
  all_time: scored ? pool(7.1, 8.4) : null, last30: null, ledger_entries: 20, days,
});
const score = { buoys: [{ id: "1300001", hours: 33, truth: steps.slice(3).map((h) => [h, h * 0.75, h * 0.42]), tcn: { ade: 2.1 }, velocity: { ade: 5.2 } }] };

async function open(page: Page, value: object) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("https://raw.githubusercontent.com/**", (route) => {
    const url = route.request().url();
    return route.fulfill({ json: url.endsWith("summary.json") ? value : url.includes("/scores/") ? score : forecast });
  });
  await page.goto("./live.html");
  await expect(page.getByRole("heading", { name: /published before the outcome/ })).toBeVisible();
  await expect(page.getByRole("img", { name: /Track of buoy/ })).toBeVisible();
  return errors;
}

for (const width of [1440, 390])
  test(`scored log at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const errors = await open(page, summary(Array.from({ length: 11 }, (_, i) => day(i + 1)), true));
    await expect(page.getByRole("row", { name: /2030-01-05/ })).toContainText("Missed");
    await expect(page.getByRole("row")).toHaveCount(12);
    await page.getByRole("button", { name: "2030-01-03" }).click();
    await expect(page.getByText("2.10 km against 5.20 km")).toBeVisible();
    await page.getByRole("img", { name: /Rolling 7-day/ }).focus();
    await page.keyboard.press("ArrowLeft");
    await expect(page.getByText("7 days to 2030-01-08")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await page.screenshot({ path: test.info().outputPath("live.png"), fullPage: true });
    expect(errors).toEqual([]);
  });

test("a new log says nothing is scored yet", async ({ page }) => {
  const errors = await open(page, summary([day(10), day(11)], false));
  await expect(page.getByText("No forecast has been scored yet")).toBeVisible();
  await expect(page.getByText("Not scored yet")).toHaveCount(3);
  expect(errors).toEqual([]);
});

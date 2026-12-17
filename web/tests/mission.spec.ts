import { test, expect } from "@playwright/test";
test("real historical mission replay and comparison", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error" && /WebGL|GL_INVALID|context lost/i.test(m.text()))
      errors.push(m.text());
  });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Earth observation" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Initialize search mission" }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "Initialize search mission" }).click();
  await expect(
    page.getByRole("heading", { name: "Trajectory probability field" }),
  ).toBeVisible();
  await expect(page.getByText("Scan 0 of 12")).toBeVisible();
  await page.getByRole("button", { name: "Step +1h" }).click();
  await expect(page.getByText("Scan 1 of 12")).toBeVisible();
  await page.getByRole("button", { name: "0h", exact: true }).click();
  await page.getByRole("button", { name: "Fork at +0h" }).click();
  await expect(page.getByText("Scan 0 of 12")).toBeVisible();
  await page.getByRole("button", { name: "Parallel Worlds" }).click();
  await expect(page.getByText("WORLD B / COUNTERFACTUAL")).toBeVisible();
  await page.getByRole("button", { name: "Step +1h" }).click();
  await expect(page.getByText("Scan 1 of 12")).toBeVisible();
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect(page.getByText("Scan 12 of 12")).toBeVisible({ timeout: 90000 });
  await expect(page.getByText("Historical truth visible")).toBeVisible();
  await expect(page.getByText("Revealed drift")).toHaveCount(2);
  await page.getByRole("button", { name: "Research Lab" }).click();
  await expect(
    page.getByRole("heading", { name: "Research Lab." }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
test("390px mobile and 1440px desktop layouts remain within viewport", async ({
  page,
}) => {
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    await expect(
      page.getByRole("button", { name: "Initialize search mission" }),
    ).toBeEnabled();
    const check = async () =>
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width + 1);
    await check();
    await page
      .getByRole("button", { name: "Initialize search mission" })
      .click();
    await expect(
      page.getByRole("heading", { name: "Trajectory probability field" }),
    ).toBeVisible();
    await check();
  }
});

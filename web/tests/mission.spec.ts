import { test, expect } from "@playwright/test";
test("live worker mission, binary observation and branching", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("./");
  await expect(page.getByRole("heading", { name: /The ocean/ })).toBeVisible();
  await page.getByLabel("Search policy").selectOption("fixed");
  await page.getByRole("button", { name: "Initialize mission" }).click();
  await expect(
    page.getByRole("heading", { name: "Probability Ocean" }),
  ).toBeVisible();
  for (let i = 0; i < 4; i++) {
    await page.getByRole("button", { name: "Next action" }).click();
    await expect(page.getByText(new RegExp(i + 1 + " / 12"))).toBeVisible();
  }
  await expect(
    page.getByRole("heading", { name: "Request directional information" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Branch both answers" }).click();
  await expect(
    page.getByRole("heading", { name: "Counterfactual worlds" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Next action" }).click();
  await expect(page.getByText(/6 \/ 12/)).toBeVisible();
  await page.getByRole("button", { name: "Rewind" }).click();
  await expect(page.getByText(/5 \/ 12/)).toBeVisible();
  await page.getByRole("button", { name: "Reveal truth" }).click();
  await expect(page.getByText(/Archived detection/)).toHaveCount(2);
  await page.getByRole("button", { name: "Research", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Research laboratory" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
test("responsive mission and live replay", async ({ page }) => {
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("./");
    await expect(
      page.getByRole("button", { name: "Initialize mission" }),
    ).toBeEnabled();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width + 1);
    await page.getByRole("button", { name: "Initialize mission" }).click();
    await expect(
      page.getByRole("heading", { name: "Probability Ocean" }),
    ).toBeVisible();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width + 1);
    await page.getByRole("button", { name: "Compare independence" }).click();
    await expect(
      page.getByRole("heading", { name: "Counterfactual worlds" }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await expect(page.getByText(/12 \/ 12/)).toBeVisible({ timeout: 120000 });
  }
});
test("saved mission reload restores posterior and step", async ({ page }) => {
  await page.goto("./");
  await page.getByLabel("Search policy").selectOption("fixed");
  await page.getByRole("button", { name: "Initialize mission" }).click();
  await expect(
    page.getByRole("heading", { name: "Probability Ocean" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Next action" }).click();
  await expect(page.getByText(/1 \/ 12/)).toBeVisible();
  await page.reload();
  await page.getByRole("button", { name: "Resume saved mission" }).click();
  await expect(
    page.getByRole("heading", { name: "Probability Ocean" }),
  ).toBeVisible();
  await expect(page.getByText(/1 \/ 12/)).toBeVisible();
  await page.getByRole("button", { name: "Next action" }).click();
  await expect(page.getByText(/2 \/ 12/)).toBeVisible();
});

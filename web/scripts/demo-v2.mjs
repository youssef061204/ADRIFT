import { chromium } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const dir = fileURLToPath(new URL("../demo-v2/", import.meta.url));
await mkdir(dir, { recursive: true });
const browser = await chromium.launch({
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  recordVideo: { dir: dir + "/raw", size: { width: 1440, height: 900 } },
});
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const base = process.env.ADRIFT_URL || "http://127.0.0.1:8765";
const pause = (ms) => page.waitForTimeout(ms);
const snap = (name) => page.screenshot({ path: dir + "/" + name + ".png" });
try {
  await page.goto(base);
  await page.getByRole("button", { name: "Initialize mission" }).waitFor();
  await page.getByLabel("Search policy").selectOption("fixed");
  await snap("01-observatory");
  await pause(2800);
  await page.getByRole("button", { name: "Initialize mission" }).click();
  await page.getByRole("heading", { name: "Probability Ocean" }).waitFor();
  await snap("02-probability");
  await pause(2600);
  const slice = page.getByLabel("Forecast time slice");
  for (const hour of [8, 18, 30, 36, 25]) {
    await slice.fill(String(hour));
    await pause(600);
  }
  const metrics = await page.evaluate(async () => {
    const gl = document.createElement("canvas").getContext("webgl2"),
      e = gl?.getExtension("WEBGL_debug_renderer_info");
    const renderer = e
      ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL)
      : gl?.getParameter(gl.RENDERER);
    const xs = [];
    let prev = performance.now();
    await new Promise((resolve) => {
      function frame(t) {
        xs.push(t - prev);
        prev = t;
        xs.length < 60 ? requestAnimationFrame(frame) : resolve();
      }
      requestAnimationFrame(frame);
    });
    xs.shift();
    xs.sort((a, b) => a - b);
    return {
      renderer,
      viewport: [1440, 900],
      interval_count: xs.length,
      median_ms: xs[Math.floor(xs.length / 2)],
      p95_ms: xs[Math.floor(xs.length * 0.95)],
      note: "rAF interval during software-rendered idle view; not GPU draw timing",
    };
  });
  for (let i = 0; i < 4; i++) {
    await page.getByRole("button", { name: "Next action" }).click();
    await page.getByText(new RegExp(i + 1 + " / 12")).waitFor();
    await pause(450);
  }
  await page
    .getByRole("heading", { name: "Request directional information" })
    .waitFor();
  await snap("03-query");
  await pause(2700);
  await page.getByRole("button", { name: "Branch both answers" }).click();
  await page.getByRole("heading", { name: "Counterfactual worlds" }).waitFor();
  await snap("04-branches");
  await pause(2800);
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByText(/12 \/ 12/).waitFor({ timeout: 120000 });
  await page.getByRole("button", { name: "Reveal truth" }).click();
  await snap("05-reveal");
  await pause(3000);
  await page.getByRole("button", { name: "Research", exact: true }).click();
  await page.getByRole("heading", { name: "Research laboratory" }).waitFor();
  await snap("06-results");
  await page.screenshot({ path: dir + "/06-results-full.png", fullPage: true });
  await pause(4000);
  await writeFile(
    dir + "/visual-metrics.json",
    JSON.stringify({ ...metrics, errors }, null, 2),
  );
} finally {
  await context.close();
  await browser.close();
}
console.log("Demo captured", dir);

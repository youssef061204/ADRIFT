import { chromium } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
const output = new URL("../demo/", import.meta.url);
await mkdir(output, { recursive: true });
const browser = await chromium.launch({
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});
const viewport = { width: 1440, height: 900 };
const context = await browser.newContext({
  viewport,
  recordVideo: {
    dir: fileURLToPath(new URL("video/", output)),
    size: viewport,
  },
});
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => {
  if (m.type() === "error") errors.push(m.text());
});
const base = process.env.ADRIFT_URL || "http://127.0.0.1:8765";
const snap = async (name) =>
  page.screenshot({ path: fileURLToPath(new URL(name + ".png", output)) });
const wait = (ms) => page.waitForTimeout(ms);
try {
  await page.goto(base);
  await page
    .getByRole("combobox", { name: "Historical drifter" })
    .selectOption("0");
  await snap("01-observatory");
  await wait(1400);
  await page.getByRole("button", { name: "Initialize search mission" }).click();
  await page
    .getByRole("heading", { name: "Trajectory probability field" })
    .waitFor({ timeout: 60000 });
  await snap("02-mission");
  const sampling = page.evaluate(async () => {
    const cn = document.createElement("canvas"),
      gl = cn.getContext("webgl2"),
      ext = gl?.getExtension("WEBGL_debug_renderer_info");
    const renderer = ext
      ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)
      : gl?.getParameter(gl.RENDERER);
    const durations = [];
    let prev = performance.now();
    await new Promise((resolve) => {
      function frame(t) {
        durations.push(t - prev);
        prev = t;
        durations.length < 60 ? requestAnimationFrame(frame) : resolve(null);
      }
      requestAnimationFrame(frame);
    });
    durations.shift();
    durations.sort((a, b) => a - b);
    return {
      renderer,
      frames: durations.length,
      medianMs: durations[Math.floor(durations.length * 0.5)],
      p95Ms: durations[Math.floor(durations.length * 0.95)],
      meanMs: durations.reduce((a, b) => a + b, 0) / durations.length,
    };
  });
  const b = await page.locator(".field-panel canvas").boundingBox();
  await page.mouse.move(b.x + b.width * 0.48, b.y + b.height * 0.55);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width * 0.64, b.y + b.height * 0.48, {
    steps: 25,
  });
  await page.mouse.up();
  const visualMetrics = await sampling;
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByText("Scan 4 of 12").waitFor();
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await snap("03-posterior");
  await page
    .getByRole("button", { name: "Parallel Worlds" })
    .click({ timeout: 60000 });
  await page.getByText("WORLD B / COUNTERFACTUAL").waitFor({ timeout: 60000 });
  await snap("04-parallel");
  await wait(1000);
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByText("Scan 12 of 12").waitFor({ timeout: 90000 });
  await page.getByText("Revealed drift").nth(1).waitFor();
  await snap("05-reveal");
  await wait(1300);
  await page.getByRole("button", { name: "Research Lab" }).click();
  await page
    .getByRole("heading", { name: "Policy effectiveness" })
    .waitFor({ timeout: 60000 });
  await snap("06-research");
  await wait(2000);
  await writeFile(
    new URL("visual-metrics.json", output),
    JSON.stringify(
      {
        viewport,
        method: "requestAnimationFrame intervals while scripted orbit begins",
        ...visualMetrics,
        medianFps:1000/visualMetrics.medianMs,
        note:"Software renderer under headless Chromium; actual hardware performance was not measured.",
        errors,
      },
      null,
      2,
    ),
  );
  console.log(JSON.stringify(visualMetrics));
} finally {
  await context.close();
  await browser.close();
}

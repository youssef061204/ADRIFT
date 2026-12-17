import { chromium } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
const browser = await chromium.launch({
  args: ["--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-webgl"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const base = process.env.ADRIFT_URL || "http://127.0.0.1:8765";
await page.addInitScript(() => {
  window.__drawCount = 0;
  for (const method of [
    "drawArrays",
    "drawElements",
    "drawArraysInstanced",
    "drawElementsInstanced",
  ]) {
    const proto = WebGL2RenderingContext.prototype;
    const original = proto[method];
    if (original)
      proto[method] = function (...args) {
        window.__drawCount++;
        return original.apply(this, args);
      };
  }
});
try {
  await page.goto(base);
  await page.getByRole("button", { name: "Initialize mission" }).click();
  await page.getByRole("heading", { name: "Probability Ocean" }).waitFor();
  const renderer = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const ext = gl?.getExtension("WEBGL_debug_renderer_info");
    return ext
      ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)
      : gl?.getParameter(gl.RENDERER);
  });
  if (!renderer || /swiftshader|software/i.test(renderer))
    throw Error("Physical GPU renderer unavailable: " + renderer);
  const canvas = await page.locator(".probability-canvas canvas").boundingBox();
  const repeats = [];
  for (let k = 0; k < 3; k++) {
    await page.mouse.move(
      canvas.x + canvas.width * 0.5,
      canvas.y + canvas.height * 0.5,
    );
    await page.mouse.down();
    const metrics = page.evaluate(async () => {
      const drawn = [];
      let prev = performance.now(),
        count = window.__drawCount,
        start = prev;
      await new Promise((resolve) => {
        function frame(t) {
          const now = window.__drawCount;
          if (now > count) {
            drawn.push(t - prev);
            prev = t;
            count = now;
          }
          if (t - start < 30000) requestAnimationFrame(frame);
          else resolve();
        }
        requestAnimationFrame(frame);
      });
      drawn.sort((a, b) => a - b);
      return {
        drawn_frames: drawn.length,
        median_ms: drawn[Math.floor(drawn.length * 0.5)],
        p95_ms: drawn[Math.floor(drawn.length * 0.95)],
        elapsed_ms: performance.now() - start,
      };
    });
    const end = Date.now() + 30000;
    let i = 0;
    while (Date.now() < end) {
      await page.mouse.move(
        canvas.x +
          canvas.width * 0.5 +
          Math.sin(i * 0.04) * canvas.width * 0.25,
        canvas.y +
          canvas.height * 0.5 +
          Math.cos(i * 0.05) * canvas.height * 0.16,
      );
      i++;
    }
    await page.mouse.up();
    repeats.push(await metrics);
  }
  const result = {
    renderer,
    viewport: [1440, 900],
    particles: 4096,
    repeats,
    note: "Intervals between WebGL draw activity during continuous orbit; actual GPU draw duration is not measured.",
  };
  await mkdir(new URL("../demo-v2/", import.meta.url), { recursive: true });
  await writeFile(
    new URL("../demo-v2/hardware-metrics.json", import.meta.url),
    JSON.stringify(result, null, 2),
  );
  console.log(result);
} finally {
  await browser.close();
}

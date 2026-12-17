import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  timeout: 180000,
  expect: { timeout: 30000 },
  use: {
    baseURL: process.env.ADRIFT_URL || "http://127.0.0.1:8765",
    viewport: { width: 1440, height: 900 },
    launchOptions: {
      args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    },
  },
});

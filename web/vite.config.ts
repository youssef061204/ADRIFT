import { defineConfig } from "vite";
export default defineConfig({
  base: "./",
  build: { rollupOptions: { input: ["index.html", "live.html", "recover.html"] } },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } },
});

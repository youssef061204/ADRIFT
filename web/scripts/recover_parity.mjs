/** The browser's forecaster has to give the same numbers as the Python one. */
import fs from "node:fs";
import assert from "node:assert/strict";
import { network } from "../src/recover.ts";

const read = (path) => fs.readFileSync(new URL(path, import.meta.url));
const model = JSON.parse(read("../public/recover/model.json"));
const raw = read("../public/recover/model.bin");
const weights = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
let worst = 0;
for (const e of JSON.parse(read("../tests/recover-examples.json"))) {
  const r = network(model, weights, e.xy, e.lat, e.lon, e.time);
  for (const key of ["mean", "sd"])
    r[key].forEach((p, h) => p.forEach((v, k) => (worst = Math.max(worst, Math.abs(v - e[key][h][k])))));
}
assert.ok(worst < 0.001, `differs by ${worst} km`);
console.log(`Browser and Python forecasts agree within ${(worst * 1e6).toFixed(0)} mm`);

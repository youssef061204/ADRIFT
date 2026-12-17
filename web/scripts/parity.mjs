import fs from "node:fs";
import assert from "node:assert/strict";
import { Planner } from "../src/planning.ts";
const fixture = JSON.parse(
  fs.readFileSync(new URL("../tests/fixtures/parity.json", import.meta.url)),
);
const paths = Float32Array.from(fixture.paths);
let planner;
let max = 0;
for (const row of fixture.records) {
  if (!planner || row.snapshot.step === 1)
    planner = new Planner(
      paths,
      row.policy,
      row.representation,
      { budget: 72 },
      7291,
    );
  const decision = planner.decide();
  assert.equal(decision?.action, row.decision?.action);
  if (decision && row.decision) {
    for (let j = 0; j < 2; j++)
      assert.ok(Math.abs(decision.point[j] - row.decision.point[j]) < 1e-3);
    assert.ok(Math.abs(decision.gain - row.decision.gain) < 1e-4);
  }
  const s = planner.apply(decision, row.answer ?? undefined);
  assert.equal(s.step, row.snapshot.step);
  assert.ok(Math.abs(s.spent_km - row.snapshot.spent_km) < 1e-3);
  assert.ok(Math.abs(s.expected - row.snapshot.expected) < 1e-4);
  for (let i = 0; i < s.weights.length; i++)
    max = Math.max(max, Math.abs(s.weights[i] - row.snapshot.weights[i]));
}
assert.ok(max < 1e-4);
console.log(
  "48 Python/browser decision and posterior parity steps, maximum weight error",
  max,
);

/**
 * Sends a simulated boat after recorded buoys and counts how often it comes within sight.
 *
 *   python -m adrift.browser tracks confirm confirm.json
 *   node scripts/recovery_test.mjs confirm.json [result.json]
 *
 * Every plan sees only the 48 hours before the last fix. The same boat also searches the two places
 * people use without a forecast: the last known position, and that position moved on at the buoy's
 * recent speed. All three sail a square spiral.
 */
import fs from "node:fs";
import { HORIZON, meets, plan, sail, steady } from "../src/recover.ts";

const model = JSON.parse(fs.readFileSync(new URL("../public/recover/model.json", import.meta.url)));
const [input, output] = process.argv.slice(2);
const buoys = JSON.parse(fs.readFileSync(input));
const cases = [];
for (const arrive of [6, 12, 24]) for (const sight of [1, 2]) cases.push({ arrive, sight });
const SPEED = 15;
const SEARCH = 8;

function spiral(sight) {
  const out = [[0, 0]];
  let [x, y] = [0, 0];
  for (let k = 0; k < 60; k++) {
    const side = 2 * sight * (Math.floor(k / 2) + 1);
    const [dx, dy] = [[1, 0], [0, 1], [-1, 0], [0, -1]][k % 4];
    out.push([(x += dx * side), (y += dy * side)]);
  }
  return out;
}
const rows = [];
for (const buoy of buoys) {
  const truth = [[0, 0], ...buoy.xy.slice(48)];
  const path = (hour) => {
    const i = Math.min(Math.floor(hour), HORIZON - 1);
    return truth[i].map((v, k) => v + (truth[i + 1][k] - v) * (hour - i));
  };
  const trained = {
    method: "trained",
    mean: [[0, 0], ...buoy.mean],
    spread: [[0, 0, 0], ...buoy.sd.map(([x, y]) => [x * x, 0, y * y])],
  };
  const drift = steady([-buoy.xy[41][0] / 6, -buoy.xy[41][1] / 6], model);
  const still = steady([0, 0], model);
  for (const { arrive, sight } of cases) {
    // A boat two hours away from the last position.
    const boat = { from: [0, -2 * SPEED], leaves: arrive - 2, speed: SPEED, hours: SEARCH, sight };
    const row = { id: buoy.id, arrive, sight };
    try {
      const route = plan(trained, boat);
      row.chance = Number(route.chance.toFixed(4));
      row.adrift = meets(route.stops, sight, path);
      row.steadyPlanned = meets(plan(drift, boat).stops, sight, path);
    } catch {
      row.adrift ??= false; // the boat can't get there within the forecast
      row.steadyPlanned ??= false;
    }
    for (const [name, f] of [["moved", drift], ["last", still]]) {
      const stops = sail(f, boat, spiral(sight));
      row[name] = !!stops && meets(stops, sight, path);
    }
    rows.push(row);
  }
}
const share = (list, key) => `${((list.filter((r) => r[key]).length / list.length) * 100).toFixed(1)}%`.padStart(7);
console.log("arrive sight  ADRIFT  steady+plan  moved  last   predicted");
for (const { arrive, sight } of cases) {
  const list = rows.filter((r) => r.arrive === arrive && r.sight === sight);
  const predicted = list.reduce((s, r) => s + (r.chance ?? 0), 0) / list.length;
  console.log(`${arrive} h`.padEnd(7), `${sight} km`, ...["adrift", "steadyPlanned", "moved", "last"].map((k) => share(list, k)), `${(predicted * 100).toFixed(1)}%`);
}
if (output) fs.writeFileSync(output, JSON.stringify(rows));

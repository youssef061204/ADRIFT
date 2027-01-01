/**
 * Where a lost buoy will be, and the route a boat should search.
 *
 * Distances are kilometres east and north of the buoy's last position. Hours count from that fix.
 */
export type Point = [east: number, north: number];
export type Model = {
  scale: number;
  layers: { name: string; shape: number[]; offset: number }[];
  calibration: number[];
  velocity_covariance: number[][][];
};
/** Mean position and covariance (xx, xy, yy) at every whole hour, starting with the last fix. */
export type Forecast = {
  mean: Point[];
  spread: [number, number, number][];
  method: "trained" | "steady";
};
export type Boat = {
  /** Where the boat leaves from. */
  from: Point;
  /** Hours after the last fix when it leaves. */
  leaves: number;
  /** km/h */
  speed: number;
  /** Hours it can search once it arrives. */
  hours: number;
  /** Farthest distance, km, at which the crew would notice the buoy. */
  sight: number;
};
export type Stop = { at: Point; hour: number };
export type Route = { stops: Stop[]; chance: number; arrives: number };

export const HISTORY = 48;
export const HORIZON = 36;
const EARTH = 6371.0088;
const radians = (degrees: number) => (degrees * Math.PI) / 180;

/** East and north kilometres from an origin to a place, along the great circle. */
export function toLocal(origin: Point, [lat, lon]: Point): Point {
  const [a, b] = [radians(origin[0]), radians(lat)];
  const d = radians(lon - origin[1]);
  const y = Math.sin(d) * Math.cos(b);
  const x = Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b) * Math.cos(d);
  const angle = Math.atan2(y, x);
  const far =
    EARTH *
    2 *
    Math.asin(
      Math.sqrt(Math.sin((b - a) / 2) ** 2 + Math.cos(a) * Math.cos(b) * Math.sin(d / 2) ** 2),
    );
  return [far * Math.sin(angle), far * Math.cos(angle)];
}

/** The latitude and longitude of a local position. */
export function toPlace(origin: Point, [east, north]: Point): Point {
  const far = Math.hypot(east, north) / EARTH;
  if (!far) return [origin[0], origin[1]];
  const angle = Math.atan2(east, north);
  const a = radians(origin[0]);
  const lat = Math.asin(Math.sin(a) * Math.cos(far) + Math.cos(a) * Math.sin(far) * Math.cos(angle));
  const lon =
    radians(origin[1]) +
    Math.atan2(Math.sin(angle) * Math.sin(far) * Math.cos(a), Math.cos(far) - Math.sin(a) * Math.sin(lat));
  return [(lat * 180) / Math.PI, ((((lon * 180) / Math.PI + 540) % 360) + 360) % 360 - 180];
}

export type Fix = { time: number; lat: number; lon: number };

const NUMBER = /^[+-]?\d+(\.\d+)?$/;

/** Reads lines of "time, latitude, longitude". Times without a zone are UTC. */
export function readFixes(text: string): Fix[] {
  const fixes: Fix[] = [];
  const lines = text.split(/\r?\n/);
  lines.forEach((line, k) => {
    if (!line.trim()) return;
    const cells = line.includes("\t") ? line.split("\t") : line.split(/[,;]/);
    const [when, lat, lon] = cells.map((c) => c.trim().replace(/^"|"$/g, ""));
    if (!fixes.length && !/\d/.test(when)) return; // a heading
    const zoned = /(Z|[+-]\d\d:?\d\d)$/i.test(when);
    const time = NUMBER.test(when)
      ? Number(when) * (Number(when) > 1e11 ? 1 : 1000)
      : Date.parse(zoned ? when : `${when.replace(" ", "T")}${when.length > 10 ? "Z" : ""}`);
    if (!Number.isFinite(time))
      throw new Error(`Line ${k + 1}: “${when}” isn't a time. Write it like 2026-06-01 14:00.`);
    if (!NUMBER.test(lat ?? "") || !NUMBER.test(lon ?? "") || Math.abs(+lat) > 90 || Math.abs(+lon) > 360)
      throw new Error(`Line ${k + 1} needs a latitude and a longitude in decimal degrees.`);
    fixes.push({ time: time / 1000, lat: +lat, lon: ((((+lon + 180) % 360) + 360) % 360) - 180 });
  });
  fixes.sort((a, b) => a.time - b.time);
  const clean = fixes.filter((f, i) => !i || f.time > fixes[i - 1].time);
  if (clean.length < 2) throw new Error("Give at least two positions, so there is a drift to follow.");
  for (let i = 1; i < clean.length; i++) {
    const [a, b] = [clean[i - 1], clean[i]];
    const moved = Math.hypot(...toLocal([a.lat, a.lon], [b.lat, b.lon]));
    if (moved / ((b.time - a.time) / 3600) > 15 && moved > 1)
      throw new Error(
        `The position at ${new Date(b.time * 1000).toISOString().slice(0, 16).replace("T", " ")} jumps ${moved.toFixed(0)} km. Remove the wrong fix.`,
      );
  }
  return clean;
}

const erf = (x: number) => {
  // Series for small values, continued fraction for large. Exact to about 1e-12.
  const a = Math.abs(x);
  if (a > 6) return Math.sign(x);
  if (a < 2.5) {
    let term = a;
    let sum = a;
    for (let n = 1; n < 60; n++) {
      term *= (-a * a) / n;
      sum += term / (2 * n + 1);
    }
    return (Math.sign(x) * 2 * sum) / Math.sqrt(Math.PI);
  }
  let f = 0;
  for (let n = 60; n > 0; n--) f = n / 2 / (a + f);
  return Math.sign(x) * (1 - Math.exp(-a * a) / (Math.sqrt(Math.PI) * (a + f)));
};
const gelu = (x: number) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** Runs the trained network on 48 hourly positions that end at the last fix. */
export function network(model: Model, weights: Float32Array, xy: Point[], lat: number, lon: number, time: number) {
  const layer = (name: string) => {
    const l = model.layers.find((x) => x.name === name)!;
    return weights.subarray(l.offset, l.offset + l.shape.reduce((a, b) => a * b, 1));
  };
  let signal = [0, 1].map((k) =>
    Float64Array.from(xy, (p, i) => (i ? p[k] - xy[i - 1][k] : 0) / model.scale),
  );
  for (const [name, reach] of [["encoder.0", 1], ["encoder.2", 2], ["encoder.4", 4]] as const) {
    const w = layer(`${name}.weight`);
    const bias = layer(`${name}.bias`);
    const from = signal;
    signal = Array.from(bias, (b, out) =>
      Float64Array.from({ length: HISTORY }, (_, t) => {
        let sum = b;
        for (let c = 0; c < from.length; c++)
          for (let k = 0; k < 5; k++)
            sum += w[(out * from.length + c) * 5 + k] * (from[c][t + (k - 2) * reach] ?? 0);
        return gelu(sum);
      }),
    );
  }
  const season = (time / (365.25 * 86400)) * 2 * Math.PI;
  const mean = (x: Float64Array) => x.reduce((a, b) => a + b, 0) / x.length;
  let values = [
    ...signal.map((c) => c[HISTORY - 1]),
    ...signal.map((c) => mean(c.subarray(HISTORY - 12))),
    ...signal.map(mean),
    ...[radians(lat), radians(lon), season].flatMap((a) => [Math.sin(a), Math.cos(a)]),
  ];
  const dense = (name: string) => {
    const w = layer(`${name}.weight`);
    return Array.from(layer(`${name}.bias`), (b, out) =>
      values.reduce((sum, v, i) => sum + v * w[out * values.length + i], b),
    );
  };
  values = dense("head.0").map(gelu);
  const out = dense("head.2");
  const path: Point[] = [];
  const sd: Point[] = [];
  const at = [0, 0];
  const variance = [0, 0];
  for (let h = 0; h < HORIZON; h++) {
    for (const k of [0, 1]) {
      at[k] += out[h * 2 + k] * model.scale;
      const step = (Math.exp(Math.min(3, Math.max(-4, out[72 + h * 2 + k]))) + 0.03) * model.scale;
      variance[k] += step ** 2;
    }
    path.push([at[0], at[1]]);
    sd.push([Math.sqrt(variance[0]) * model.calibration[h], Math.sqrt(variance[1]) * model.calibration[h]]);
  }
  return { mean: path, sd };
}

/** The trained forecast when the last 48 hours are well covered, otherwise steady drift. */
export function forecast(model: Model, weights: Float32Array, fixes: Fix[]): Forecast {
  const last = fixes[fixes.length - 1];
  const origin: Point = [last.lat, last.lon];
  const track = fixes.map((f) => ({
    hour: (f.time - last.time) / 3600,
    at: toLocal(origin, [f.lat, f.lon]),
  }));
  const position = (hour: number): Point => {
    const i = Math.max(1, track.findIndex((t) => t.hour >= hour));
    const [a, b] = [track[i - 1], track[i]];
    const share = (hour - a.hour) / (b.hour - a.hour);
    return [a.at[0] + (b.at[0] - a.at[0]) * share, a.at[1] + (b.at[1] - a.at[1]) * share];
  };
  const recent = track.filter((t) => t.hour >= 1 - HISTORY - 0.5);
  const covered =
    track[0].hour <= 1 - HISTORY && recent.every((t, i) => !i || t.hour - recent[i - 1].hour <= 3.5);
  if (covered && Math.abs(last.lat) <= 75) {
    const xy = Array.from({ length: HISTORY }, (_, i) => position(i + 1 - HISTORY));
    const { mean, sd } = network(model, weights, xy, last.lat, last.lon, last.time);
    return {
      method: "trained",
      mean: [[0, 0], ...mean],
      spread: [[0, 0, 0], ...sd.map(([x, y]) => [x * x, 0, y * y] as [number, number, number])],
    };
  }
  const back = Math.max(track[0].hour, -6);
  const start = position(back);
  return steady([start[0] / back, start[1] / back], model);
}

/** Constant drift, with the spread this method showed on 2017–2024 buoys. */
export function steady(velocity: Point, model: Model): Forecast {
  return {
    method: "steady",
    mean: Array.from({ length: HORIZON + 1 }, (_, h) => [velocity[0] * h, velocity[1] * h]),
    spread: [
      [0, 0, 0],
      ...model.velocity_covariance.map((c) => [c[0][0], c[0][1], c[1][1]] as [number, number, number]),
    ],
  };
}

/** The value of an hourly series at any hour. Past the end, the last hour's change continues. */
function between<T extends number[]>(series: T[], hour: number): T {
  const i = Math.min(Math.floor(hour), series.length - 2);
  return series[i].map((v, k) => v + (series[i + 1][k] - v) * (hour - i)) as T;
}
export const centre = (f: Forecast, hour: number) => between(f.mean, hour);

/** Axes of the area that holds the buoy with the given chance. */
export function area(f: Forecast, hour: number, chance = 0.9) {
  const [xx, xy, yy] = between(f.spread, hour);
  const middle = (xx + yy) / 2;
  const reach = Math.hypot((xx - yy) / 2, xy);
  const scale = Math.sqrt(-2 * Math.log(1 - chance));
  return {
    long: scale * Math.sqrt(Math.max(0, middle + reach)),
    short: scale * Math.sqrt(Math.max(0, middle - reach)),
    angle: 0.5 * Math.atan2(2 * xy, xx - yy),
  };
}

function random(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Possible drift paths. Each wanders like a random walk that matches the spread at every hour. */
function drifts(f: Forecast, count: number): Float64Array[] {
  const next = random(7291);
  const normal = () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next());
  return Array.from({ length: count }, () => {
    const path = new Float64Array(f.mean.length * 2);
    const z = [0, 0];
    let before = 0;
    for (let h = 1; h < f.mean.length; h++) {
      const [xx, xy, yy] = f.spread[h];
      const size = Math.max(before, xx + yy);
      // Correlation between hours falls as the spread grows.
      const keep = Math.sqrt(before / size);
      for (const k of [0, 1]) z[k] = z[k] * keep + normal() * Math.sqrt(1 - keep * keep);
      before = size;
      const a = Math.sqrt(xx);
      const b = xy / a;
      path[h * 2] = f.mean[h][0] + a * z[0];
      path[h * 2 + 1] = f.mean[h][1] + b * z[0] + Math.sqrt(Math.max(0, yy - b * b)) * z[1];
    }
    return path;
  });
}

const STEP = 1 / 12; // hours between checks

/** Whether a boat on these stops comes within sight of a path, given as a position by hour. */
export function meets(stops: Stop[], sight: number, path: (hour: number) => Point) {
  let leg = 1;
  let before: Point | null = null;
  const end = stops[stops.length - 1].hour;
  for (let hour = stops[0].hour; ; hour = Math.min(end, hour + STEP)) {
    while (leg < stops.length - 1 && stops[leg].hour < hour) leg++;
    const [a, b] = [stops[leg - 1], stops[leg]];
    const share = b.hour > a.hour ? (hour - a.hour) / (b.hour - a.hour) : 1;
    const buoy = path(hour);
    const gap: Point = [
      a.at[0] + (b.at[0] - a.at[0]) * share - buoy[0],
      a.at[1] + (b.at[1] - a.at[1]) * share - buoy[1],
    ];
    // Closest approach since the last check, so a pass between checks isn't missed.
    let close = Math.hypot(...gap);
    if (before) {
      const d: Point = [gap[0] - before[0], gap[1] - before[1]];
      const size = d[0] ** 2 + d[1] ** 2;
      const t = size ? Math.min(1, Math.max(0, -(before[0] * d[0] + before[1] * d[1]) / size)) : 0;
      close = Math.hypot(before[0] + d[0] * t, before[1] + d[1] * t);
    }
    if (close <= sight) return true;
    if (hour >= end) return false;
    before = gap;
  }
}

/** Corners of a square spiral, or of parallel lanes, around nothing in particular. */
function spiral(spacing: number, length: number): Point[] {
  const out: Point[] = [[0, 0]];
  let [x, y] = [0, 0];
  let done = 0;
  for (let k = 0; done < length; k++) {
    const side = spacing * (Math.floor(k / 2) + 1);
    const [dx, dy] = [[1, 0], [0, 1], [-1, 0], [0, -1]][k % 4];
    x += dx * side;
    y += dy * side;
    done += side;
    out.push([x, y]);
  }
  return out;
}

/** Sails corners given relative to the moving centre of the forecast, until the time runs out. */
export function sail(f: Forecast, boat: Boat, corners: Point[]): Stop[] | null {
  const reach = (from: Stop, corner: Point): Stop | null => {
    // The corner drifts with the forecast, so solve for when the boat catches it.
    let hour = from.hour;
    for (let i = 0; i < 60; i++) {
      const c = centre(f, hour);
      const at: Point = [c[0] + corner[0], c[1] + corner[1]];
      const next = from.hour + Math.hypot(at[0] - from.at[0], at[1] - from.at[1]) / boat.speed;
      if (!Number.isFinite(next) || next > HORIZON + 48) return null;
      if (Math.abs(next - hour) < 1e-4) return { at, hour: next };
      hour = next;
    }
    return null;
  };
  const first = reach({ at: boat.from, hour: boat.leaves }, corners[0]);
  if (!first) return null;
  const stops = [first];
  const end = first.hour + boat.hours;
  for (const corner of corners.slice(1)) {
    const from = stops[stops.length - 1];
    const next = reach(from, corner);
    if (!next) break;
    if (next.hour >= end) {
      const share = (end - from.hour) / (next.hour - from.hour);
      stops.push({
        at: [from.at[0] + (next.at[0] - from.at[0]) * share, from.at[1] + (next.at[1] - from.at[1]) * share],
        hour: end,
      });
      break;
    }
    stops.push(next);
  }
  return stops;
}

/** Tries search patterns on possible drifts and keeps the one most likely to come within sight. */
export function plan(f: Forecast, boat: Boat): Route {
  const sample = drifts(f, 1500).map((p) => (hour: number): Point => {
    const i = Math.min(Math.floor(hour), HORIZON - 1);
    const s = hour - i;
    return [
      p[i * 2] + (p[i * 2 + 2] - p[i * 2]) * s,
      p[i * 2 + 1] + (p[i * 2 + 3] - p[i * 2 + 1]) * s,
    ];
  });
  const start = sail(f, boat, [[0, 0]]);
  if (!start) throw new Error("The boat is too slow to catch the buoy.");
  const arrives = start[0].hour;
  if (arrives + boat.hours > HORIZON + 1e-9)
    throw new Error(
      `The forecast covers ${HORIZON} hours after the last position. This boat would arrive after ${arrives.toFixed(0)} hours and search for ${boat.hours}. Leave sooner, or search for less time.`,
    );
  const ellipse = area(f, arrives + boat.hours / 2);
  const stretch = Math.sqrt(ellipse.long / Math.max(ellipse.short, 1e-6));
  let best: Route | null = null;
  const score = (corners: Point[], paths: typeof sample) => {
    const stops = sail(f, boat, corners);
    if (!stops) return;
    const chance = paths.filter((p) => meets(stops, boat.sight, p)).length / paths.length;
    return { stops, chance, arrives: stops[0].hour };
  };
  const tries: Point[][] = [];
  for (const spacing of [1, 1.4, 1.8, 2.2, 2.8, 3.6])
    for (const shape of stretch > 1.1 ? [1, stretch] : [1])
      for (const turn of shape === 1 ? [0, Math.PI / 4] : [0]) {
        const angle = shape === 1 ? turn : ellipse.angle;
        const [c, s] = [Math.cos(angle), Math.sin(angle)];
        tries.push(
          spiral(spacing * boat.sight, boat.speed * boat.hours * 1.5 + 1).map(([x, y]) => {
            const [u, v] = [x * shape, y / shape];
            return [u * c - v * s, u * s + v * c];
          }),
        );
      }
  for (const corners of tries) {
    const route = score(corners, sample);
    if (route && (!best || route.chance > best.chance)) best = route;
  }
  if (!best) throw new Error("No route reaches the buoy in time.");
  return best;
}

/** The route as a GPX file for a chartplotter. */
export function gpx(route: Route, origin: Point, fixTime: number, name: string) {
  const escape = (s: string) => s.replace(/[<>&"]/g, (c) => `&#${c.charCodeAt(0)};`);
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<gpx version="1.1" creator="ADRIFT" xmlns="http://www.topografix.com/GPX/1/1">',
    `<rte><name>${escape(name)}</name>`,
    ...route.stops.map(({ at, hour }, i) => {
      const [lat, lon] = toPlace(origin, at);
      const time = new Date((fixTime + hour * 3600) * 1000).toISOString().slice(0, 19);
      return `<rtept lat="${lat.toFixed(5)}" lon="${lon.toFixed(5)}"><time>${time}Z</time><name>S${String(i + 1).padStart(2, "0")}</name></rtept>`;
    }),
    "</rte></gpx>",
  ].join("\n");
}

export type Point = [number, number];
export type Scenario = {
  id: string;
  wmo: number;
  time: number;
  lat: number;
  lon: number;
  track: Point[];
};
export type State = {
  id: string;
  scenario: string;
  strategy: string;
  model: string;
  seed: number;
  particles: number;
  step: number;
  history: Point[];
  route: Point[];
  weights: number[];
  candidates: { point: Point; gain: number }[];
  expected: number;
  truth: Point[] | null;
  score: number | null;
};
export type Experiment = {
  count: number;
  models: {
    name: string;
    ade: number;
    fde: number;
    energy: number;
    coverage: number;
  }[];
  strategies: {
    name: string;
    score: number;
    low: number;
    high: number;
    count?: number;
    km?: number;
  }[];
  delta?: { mean: number; low: number; high: number };
  matchedDistance?: {
    count: number;
    distance_km: number;
    coherent: { mean: number; low: number; high: number };
    shuffled: { mean: number; low: number; high: number };
    difference: { mean: number; low: number; high: number };
  };
};
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(
    "/api/v1" + path,
    body === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) throw Error(await r.text());
  return r.json();
}
export async function trajectories(id: string) {
  const r = await fetch("/api/v1/missions/" + id + "/particles");
  if (!r.ok) throw Error(await r.text());
  return new Float32Array(await r.arrayBuffer());
}
export const fmt = (n: number, d = 1) => n.toFixed(d);
export const pct = (n: number | null) =>
  n === null ? "-" : `${(n * 100).toFixed(1)}%`;
export const strategies: Record<string, string> = {
  coherent: "Coherent search",
  shuffled: "Time-shuffled",
  independent: "Independent",
  greedy: "Greedy",
  pursuit: "Mean pursuit",
  square: "Expanding square",
  sweep: "Systematic sweep",
};
export const models: Record<string, string> = {
  physics: "Physics ensemble",
  damped: "Damped velocity",
  velocity: "Constant velocity",
  stationary: "Stationary",
  boosted: "Boosted trees",
  tcn: "Temporal CNN",
};
export const utc = (t: number) =>
  new Date(t * 1000).toISOString().replace("T", " ").slice(0, 16) + " UTC";

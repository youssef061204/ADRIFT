/** Deterministic search kernel shared by the standalone web worker and tests. */
export type Point = [number, number];
export type Representation = "coherent" | "independent";
export type Policy =
  | "no_query"
  | "fixed"
  | "random"
  | "entropy"
  | "blind"
  | "adaptive"
  | "greedy"
  | "mppi";

export interface Config {
  budget: number;
  speed: number;
  radius: number;
  peak: number;
  horizon: number;
  width: number;
  wait: boolean;
  half: boolean;
  reliability: number;
  query_start: number;
  query_end: number;
  steps: number;
}
export const DEFAULT_CONFIG: Config = {
  budget: 96,
  speed: 8,
  radius: 2,
  peak: 0.85,
  horizon: 3,
  width: 6,
  wait: true,
  half: true,
  reliability: 0.85,
  query_start: 2,
  query_end: 7,
  steps: 12,
};

export interface ScanDecision {
  action: "scan";
  point: Point;
  cost: number;
  gain: number;
  immediate_gain: number;
}
export interface QueryBranch {
  answer: 0 | 1;
  probability: number;
  gain: number;
  next_point?: Point | null;
}
export interface QueryDecision {
  action: "query";
  point: Point;
  normal: Point;
  threshold: number;
  cost: number;
  gain: number;
  answer_probability: number;
  entropy: number;
  branches: QueryBranch[];
  scan_gain?: number;
  voi?: number;
}
export type Decision = ScanDecision | QueryDecision;
export type Event =
  | (Decision & { answer?: 0 | 1 })
  | { action: "idle"; point: Point; cost: number };
export interface Snapshot {
  step: number;
  route: Point[];
  position: Point;
  spent_km: number;
  remaining_km: number;
  queried: boolean;
  weights: number[];
  effective_particles: number;
  expected: number;
  events: Event[];
}

const f32 = Math.fround;
const d = f32(Math.SQRT1_2);
const NORMALS: Point[] = [
  [1, 0],
  [0, 1],
  [d, d],
  [d, -d],
];
const dot = (point: Point, normal: Point) =>
  f32(f32(point[0] * normal[0]) + f32(point[1] * normal[1]));
export const queryProbability = (
  point: Point,
  normal: Point,
  threshold: number,
  reliability: number,
) => (dot(point, normal) >= threshold ? reliability : 1 - reliability);

export function weightUpdate(
  weights: Float32Array,
  likelihood: ArrayLike<number>,
): Float32Array {
  const result = new Float64Array(weights.length);
  let maxLog = -Infinity;
  for (let i = 0; i < result.length; i++) {
    const value = Math.log(weights[i]) + Math.log(likelihood[i]);
    result[i] = value;
    maxLog = Math.max(maxLog, value);
  }
  if (!Number.isFinite(maxLog))
    throw new Error("Observation impossible in ensemble");
  let sum = 0;
  for (let i = 0; i < result.length; i++) {
    result[i] = Math.exp(result[i] - maxLog);
    sum += result[i];
  }
  return Float32Array.from(result, (v) => v / sum);
}

// The three loops below handle every particle for every candidate position. They
// take plain arrays, not object fields, so the engine compiles them to tight code.
function detection(
  east: Float32Array,
  north: Float32Array,
  x: number,
  y: number,
  peak: number,
  variance: number,
): Float32Array {
  const output = new Float32Array(east.length);
  for (let i = 0; i < output.length; i++) {
    const de = f32(east[i] - x),
      dn = f32(north[i] - y);
    output[i] = (-0.5 * f32(f32(de * de) + f32(dn * dn))) / variance;
  }
  // Below -104 the exponential is zero in single precision.
  for (let i = 0; i < output.length; i++)
    output[i] = output[i] < -104 ? 0 : peak * f32(Math.exp(output[i]));
  return output;
}

function totalProduct(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += f32(a[i] * b[i]);
  return sum;
}

function product(a: Float32Array, b: Float32Array): Float32Array {
  const output = new Float32Array(a.length);
  for (let i = 0; i < output.length; i++) output[i] = a[i] * b[i];
  return output;
}

interface Move {
  vector: Point;
  cost: number;
}
interface BeamNode {
  position: Point;
  remaining: number;
  mass: Float32Array;
  miss?: Float32Array;
  root: number;
  gain: number;
}
const add = (a: Point, b: Point): Point => [f32(a[0] + b[0]), f32(a[1] + b[1])];

export class Planner {
  readonly config: Config;
  readonly paths: Float32Array;
  readonly n: number;
  readonly policy: Policy;
  readonly representation: Representation;
  readonly seed: number;
  private readonly moves: Move[] = [];
  private readonly cloud: Float32Array;
  private readonly prior: Float32Array;
  // One array per step and searcher position. Different routes, query answers and
  // later decisions keep reaching the same positions.
  private readonly misses: Map<string, Float32Array>[] = [];
  step = 0;
  position: Point = [0, 0];
  route: Point[] = [[0, 0]];
  weights: Float32Array;
  spent = 0;
  queried = false;
  survival = 1;
  events: Event[] = [];

  constructor(
    paths: Float32Array,
    policy: Policy = "adaptive",
    representation: Representation = "coherent",
    config: Partial<Config> = {},
    seed = 7291,
  ) {
    if (
      !paths.length ||
      paths.length % 72 !== 0 ||
      !paths.every(Number.isFinite)
    ) {
      throw new Error("Expected finite [N,36,2] forecast positions");
    }
    this.config = { ...DEFAULT_CONFIG, ...config };
    const c = this.config;
    if (
      c.budget < 0 ||
      c.budget > c.steps * c.speed ||
      c.speed <= 0 ||
      c.radius <= 0 ||
      c.peak <= 0 ||
      c.peak >= 1 ||
      c.reliability < 0.5 ||
      c.reliability > 1 ||
      c.horizon < 1 ||
      c.width < 1 ||
      c.steps < 1 ||
      c.steps > 12
    ) {
      throw new Error("Invalid planner configuration");
    }
    this.paths = paths;
    this.n = paths.length / 72;
    this.policy = policy;
    this.representation = representation;
    this.seed = seed;
    this.prior = new Float32Array(this.n).fill(1 / this.n);
    this.weights = this.prior.slice();
    // SoA layout mirrors Python, minimizing strided reads in the inner loop.
    this.cloud = new Float32Array(c.steps * 2 * this.n);
    for (let step = 0; step < c.steps; step++) {
      for (let i = 0; i < this.n; i++) {
        this.cloud[step * 2 * this.n + i] = paths[i * 72 + (24 + step) * 2];
        this.cloud[(step * 2 + 1) * this.n + i] =
          paths[i * 72 + (24 + step) * 2 + 1];
      }
    }
    if (c.wait) this.moves.push({ vector: [0, 0], cost: 0 });
    for (let i = 0; i < 8; i++) {
      const angle = (i * Math.PI) / 4;
      this.moves.push({
        vector: [
          f32(f32(Math.cos(angle)) * c.speed),
          f32(f32(Math.sin(angle)) * c.speed),
        ],
        cost: c.speed,
      });
    }
    if (c.half) {
      for (let i = 0; i < 8; i += 2) {
        const angle = (i * Math.PI) / 4;
        this.moves.push({
          vector: [
            f32((f32(Math.cos(angle)) * c.speed) / 2),
            f32((f32(Math.sin(angle)) * c.speed) / 2),
          ],
          cost: c.speed / 2,
        });
      }
    }
  }

  private hit(point: Point, step: number): Float32Array {
    return detection(
      this.coordinates(step, 0),
      this.coordinates(step, 1),
      point[0],
      point[1],
      this.config.peak,
      this.config.radius * this.config.radius,
    );
  }

  /** East (0) or north (1) coordinates of every particle at a step. */
  private coordinates(step: number, axis: 0 | 1): Float32Array {
    const start = (step * 2 + axis) * this.n;
    return this.cloud.subarray(start, start + this.n);
  }

  private immediate(point: Point, step: number, weights: Float32Array): number {
    const hit = this.hit(point, step);
    let value = 0;
    for (let i = 0; i < hit.length; i++) value += weights[i] * hit[i];
    return value;
  }

  /** Chance each particle stays unseen after searching at a point. */
  private missed(point: Point, step: number): Float32Array {
    const key = point[0] + "," + point[1];
    const known = (this.misses[step] ??= new Map());
    let output = known.get(key);
    if (output) return output;
    const hit = this.hit(point, step);
    if (this.representation === "independent") {
      let marginal = 0;
      for (let i = 0; i < hit.length; i++) marginal += hit[i];
      output = hit.fill(1 - f32(marginal / this.n));
    } else {
      output = hit;
      for (let i = 0; i < hit.length; i++) output[i] = 1 - hit[i];
    }
    known.set(key, output);
    return output;
  }

  private beam(
    position: Point,
    weights: Float32Array,
    step: number,
    remaining: number,
    depth: number,
  ): ScanDecision[] {
    depth = Math.min(depth, this.config.steps - step);
    let nodes: BeamNode[] = [
      { position, remaining, mass: weights, root: 0, gain: 0 },
    ];
    const best = new Map<number, number>();
    for (let offset = 0; offset < depth; offset++) {
      const next: BeamNode[] = [];
      for (const node of nodes) {
        for (let j = 0; j < this.moves.length; j++) {
          const move = this.moves[j];
          if (node.remaining < move.cost - 1e-5) continue;
          const p = add(node.position, move.vector);
          const miss = this.missed(p, step + offset);
          const gain = 1 - totalProduct(node.mass, miss);
          const root = offset === 0 ? j : node.root;
          best.set(root, Math.max(best.get(root) ?? 0, gain));
          next.push({
            position: p,
            remaining: f32(node.remaining - move.cost),
            mass: node.mass,
            miss,
            root,
            gain,
          });
        }
      }
      if (!next.length) break;
      next.sort((a, b) => b.gain - a.gain);
      nodes = next.slice(0, this.config.width);
      // Only positions that are searched further need the updated particle masses.
      if (offset + 1 < depth)
        for (const node of nodes)
          node.mass = product(node.mass, node.miss!);
    }
    return Array.from(best.entries())
      .sort((a, b) => b[1] - a[1] || a[0] - b[0])
      .map(([i, gain]) => {
        const move = this.moves[i],
          point = add(position, move.vector);
        return {
          action: "scan",
          point,
          cost: move.cost,
          gain,
          immediate_gain: this.immediate(point, step, weights),
        };
      });
  }

  private positionAt(step: number, index: number): Point {
    return [
      this.cloud[2 * step * this.n + index],
      this.cloud[(2 * step + 1) * this.n + index],
    ];
  }

  private query(
    normal: Point,
    threshold: number,
    depth: number,
  ): QueryDecision {
    const probabilities = Float64Array.from({ length: this.n }, (_, i) =>
      queryProbability(
        this.positionAt(this.step, i),
        normal,
        threshold,
        this.config.reliability,
      ),
    );
    const chance = probabilities.reduce(
      (s, v, i) => s + this.weights[i] * v,
      0,
    );
    const branches: QueryBranch[] = ([0, 1] as const).map((answer) => {
      const likelihood = Float64Array.from(probabilities, (p) =>
        answer ? p : 1 - p,
      );
      const probability = likelihood.reduce(
        (sum, p, i) => sum + this.weights[i] * p,
        0,
      );
      if (probability <= 1e-12)
        return { answer, probability: 0, gain: 0, next_point: null };
      let posterior = weightUpdate(this.weights, likelihood);
      if (this.representation === "independent") posterior = this.prior;
      else if (this.policy === "blind") posterior = this.weights;
      const moves =
        depth > 1
          ? this.beam(
              this.position,
              posterior,
              this.step + 1,
              this.config.budget - this.spent,
              depth - 1,
            )
          : [];
      return {
        answer,
        probability,
        gain: moves[0]?.gain ?? 0,
        next_point: moves[0]?.point ?? null,
      };
    });
    return {
      action: "query",
      point: [...this.position],
      normal,
      threshold,
      cost: 0,
      gain: branches.reduce((s, b) => s + b.probability * b.gain, 0),
      answer_probability: chance,
      entropy:
        chance <= 0 || chance >= 1
          ? 0
          : -chance * Math.log(chance) - (1 - chance) * Math.log(1 - chance),
      branches,
    };
  }

  private medianProjection(normal: Point): number {
    const values = Array.from({ length: this.n }, (_, i) => ({
      value: dot(this.positionAt(this.step, i), normal),
      weight: this.weights[i],
    }));
    values.sort((a, b) => a.value - b.value);
    let mass = 0;
    for (const item of values) {
      mass += item.weight;
      if (mass >= 0.5) return item.value;
    }
    return values.at(-1)!.value;
  }

  decide(): Decision | null {
    if (this.step >= this.config.steps) return null;
    const depth =
      this.policy === "greedy"
        ? 1
        : Math.min(this.config.horizon, this.config.steps - this.step);
    const proposals = this.beam(
      this.position,
      this.weights,
      this.step,
      this.config.budget - this.spent,
      depth,
    );
    const scan = proposals[0] ?? null,
      c = this.config;
    if (this.policy === "mppi")
      throw new Error("MPPI is available through the Python research runner");
    if (
      this.queried ||
      this.policy === "no_query" ||
      this.policy === "greedy" ||
      (this.policy === "adaptive" &&
        this.representation === "independent" &&
        c.wait) ||
      this.step < c.query_start ||
      this.step > c.query_end
    )
      return scan;
    const fixedStep = Math.max(c.query_start, Math.min(4, c.query_end));
    if (
      ["fixed", "blind", "entropy"].includes(this.policy) &&
      this.step !== fixedStep
    )
      return scan;
    if (
      this.policy === "random" &&
      this.step !==
        c.query_start +
          (this.seed % Math.max(1, c.query_end - c.query_start + 1))
    )
      return scan;
    let choices: QueryDecision[];
    if (this.policy === "fixed" || this.policy === "blind")
      choices = [this.query(NORMALS[0], 0, depth)];
    else if (this.policy === "random") {
      const normal = NORMALS[this.seed % NORMALS.length];
      let sum = 0;
      for (let i = 0; i < this.n; i++)
        sum += dot(this.positionAt(this.step, i), normal);
      choices = [this.query(normal, f32(sum / this.n), depth)];
    } else {
      choices = NORMALS.map((normal) =>
        this.query(normal, this.medianProjection(normal), depth),
      );
    }
    choices.sort((a, b) =>
      this.policy === "entropy" ? b.entropy - a.entropy : b.gain - a.gain,
    );
    const chosen = choices[0];
    chosen.scan_gain = scan?.gain ?? 0;
    chosen.voi = chosen.gain - chosen.scan_gain;
    return this.policy === "adaptive" && chosen.voi <= 1e-8 ? scan : chosen;
  }

  apply(decision: Decision | null, answer?: 0 | 1): Snapshot {
    if (this.step >= this.config.steps)
      throw new Error("Mission already complete");
    let event: Event;
    if (!decision)
      event = { action: "idle", point: [...this.position], cost: 0 };
    else if (decision.action === "scan") {
      const point: Point = [f32(decision.point[0]), f32(decision.point[1])];
      const cost = Math.hypot(
        point[0] - this.position[0],
        point[1] - this.position[1],
      );
      if (
        !point.every(Number.isFinite) ||
        cost > this.config.speed + 1e-4 ||
        this.spent + cost > this.config.budget + 1e-4
      )
        throw new Error("Travel budget exceeded");
      this.spent += cost;
      const miss = this.hit(point, this.step).map((hit) => 1 - hit);
      let probability = 0;
      for (let i = 0; i < this.n; i++) probability += this.weights[i] * miss[i];
      this.survival *= probability;
      if (this.representation === "coherent")
        this.weights = weightUpdate(this.weights, miss);
      this.position = point;
      event = { ...decision, point, cost };
    } else {
      if (
        this.queried ||
        answer === undefined ||
        !([0, 1] as number[]).includes(answer) ||
        Math.hypot(
          decision.point[0] - this.position[0],
          decision.point[1] - this.position[1],
        ) > 1e-4
      )
        throw new Error("Query requires one answer and stationary position");
      if (this.representation === "coherent" && this.policy !== "blind") {
        const likelihood = Float64Array.from({ length: this.n }, (_, i) => {
          const p = queryProbability(
            this.positionAt(this.step, i),
            decision.normal,
            decision.threshold,
            this.config.reliability,
          );
          return answer ? p : 1 - p;
        });
        this.weights = weightUpdate(this.weights, likelihood);
      }
      this.queried = true;
      event = { ...decision, answer };
    }
    this.misses[this.step]?.clear();
    this.step++;
    this.route.push([...this.position]);
    this.events.push(event);
    return this.snapshot();
  }

  snapshot(): Snapshot {
    return {
      step: this.step,
      route: this.route.map((p) => [...p]),
      position: [...this.position],
      spent_km: this.spent,
      remaining_km: Math.max(0, this.config.budget - this.spent),
      queried: this.queried,
      weights: Array.from(this.weights),
      effective_particles: 1 / this.weights.reduce((sum, w) => sum + w * w, 0),
      expected: 1 - this.survival,
      events: this.events.map((e) => ({ ...e, point: [...e.point] })),
    };
  }

  restore(state: Snapshot): Snapshot {
    this.step = 0;
    this.position = [0, 0];
    this.route = [[0, 0]];
    this.weights = this.prior.slice();
    this.spent = 0;
    this.queried = false;
    this.survival = 1;
    this.events = [];
    for (const event of state.events)
      this.apply(
        event.action === "idle" ? null : event,
        event.action === "query" ? event.answer : undefined,
      );
    return this.snapshot();
  }
}

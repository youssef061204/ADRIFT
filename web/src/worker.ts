import {
  Planner,
  type Config,
  type Policy,
  type Representation,
  type Decision,
  type Snapshot,
} from "./planning";

type Request = {
  id: number | string;
  op: "init" | "decide" | "apply" | "restore" | "snapshot" | "dispose";
  key: string;
  paths?: Float32Array | ArrayBuffer;
  policy?: Policy;
  representation?: Representation;
  config?: Partial<Config>;
  seed?: number;
  decision?: Decision | null;
  answer?: 0 | 1;
  snapshot?: Snapshot;
};
const planners = new Map<string, Planner>();
self.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    let result: unknown;
    if (request.op === "init") {
      if (!request.paths) throw new Error("Missing particle buffer");
      const paths =
        request.paths instanceof Float32Array
          ? request.paths
          : new Float32Array(request.paths);
      const p = new Planner(
        paths,
        request.policy,
        request.representation,
        request.config,
        request.seed,
      );
      planners.set(request.key, p);
      result = p.snapshot();
    } else if (request.op === "dispose") {
      planners.delete(request.key);
      result = null;
    } else {
      const p = planners.get(request.key);
      if (!p) throw new Error("Uninitialized mission");
      if (request.op === "decide") result = p.decide();
      else if (request.op === "apply")
        result = p.apply(request.decision ?? null, request.answer);
      else if (request.op === "restore") {
        if (!request.snapshot) throw new Error("Missing snapshot");
        result = p.restore(request.snapshot);
      } else result = p.snapshot();
    }
    self.postMessage({ id: request.id, key: request.key, ok: true, result });
  } catch (error) {
    self.postMessage({
      id: request.id,
      key: request.key,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    });
  }
};

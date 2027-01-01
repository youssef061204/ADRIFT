import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Compass,
  Database,
  Eye,
  GitBranch,
  Globe2,
  Layers,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Target,
  Waves,
} from "lucide-react";
import { Globe } from "./Scene";
import { Probability, type Point, type VisualState } from "./Probability";
import type { Scenario } from "./api";
import type { Decision, Snapshot } from "./planning";
import { Frontier } from "./Frontier";
import "./v2.css";

type Case = Scenario & {
  history: Point[];
  truth: Point[];
  particles: number;
  pathsFile: string;
  sha256: string;
  model: string;
  seed: number;
  source: string;
  wind: Point[] | null;
  wind_mask: boolean[] | null;
};
type World = {
  key: string;
  policy: string;
  representation: string;
  snapshot: Snapshot;
  decision: Decision | null;
  truth?: Point[];
};
const BASE = import.meta.env.BASE_URL + "bundles/";
const pct = (x: number) => (100 * x).toFixed(1) + "%";
const labels: Record<string, string> = {
  adaptive: "Adaptive observation",
  fixed: "Fixed observation",
  blind: "Observation blind",
  no_query: "Search only",
  entropy: "Maximum entropy",
  random: "Scheduled random",
};
const fetchJson = async <T,>(file: string): Promise<T> => {
  const r = await fetch(BASE + file);
  if (!r.ok) throw Error(file + " unavailable");
  return r.json();
};
const clock = (t: number) =>
  new Date(t * 1000).toISOString().replace("T", " ").slice(0, 16) + " UTC";
function revealedScore(w: World, c: Case) {
  let survival = 1;
  w.snapshot.events.forEach((e, i) => {
    if (e.action !== "scan") return;
    const t = c.truth[24 + i];
    survival *=
      1 -
      0.85 *
        Math.exp(
          (-0.5 * ((t[0] - e.point[0]) ** 2 + (t[1] - e.point[1]) ** 2)) / 4,
        );
  });
  return 1 - survival;
}
class Client {
  worker = new Worker(new URL("./worker.ts", import.meta.url), {
    type: "module",
  });
  next = 0;
  pending = new Map<
    number,
    { resolve: (value: any) => void; reject: (e: Error) => void }
  >();
  constructor() {
    this.worker.onmessage = (e) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      if (e.data.ok) p.resolve(e.data.result);
      else p.reject(Error(e.data.error));
    };
    this.worker.onerror = (e) => {
      for (const p of this.pending.values()) p.reject(Error(e.message));
      this.pending.clear();
    };
  }
  send<T>(command: Record<string, unknown>): Promise<T> {
    return new Promise((resolve, reject) => {
      const id = ++this.next;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, ...command });
    });
  }
  dispose() {
    this.worker.terminate();
    for (const p of this.pending.values()) p.reject(Error("Worker terminated"));
    this.pending.clear();
  }
}
function savedMission() {
  try {
    return sessionStorage.getItem("adrift-mission-v2");
  } catch {
    return null;
  }
}

function App() {
  const [catalog, setCatalog] = useState<Scenario[]>([]),
    [selected, setSelected] = useState<Scenario>(),
    [mission, setMission] = useState<Case>(),
    [paths, setPaths] = useState<Float32Array>(),
    [worlds, setWorlds] = useState<World[]>([]);
  const [view, setView] = useState("Observatory"),
    [policy, setPolicy] = useState("adaptive"),
    [budget, setBudget] = useState(96),
    [activeBudget, setActiveBudget] = useState(96),
    [hour, setHour] = useState(25),
    [top, setTop] = useState(false),
    [reset, setReset] = useState(0),
    [busy, setBusy] = useState(false),
    [playing, setPlaying] = useState(false),
    [error, setError] = useState(""),
    [answer, setAnswer] = useState<0 | 1 | undefined>(),
    [report, setReport] = useState<any>(),
    [legacy, setLegacy] = useState<any>(),
    [controls, setControls] = useState<any>();
  const client = useRef<Client | null>(null),
    history = useRef<World[][]>([]),
    guard = useRef(false);
  useEffect(() => {
    client.current = new Client();
    fetchJson<Scenario[]>("catalog.json")
      .then((s) => {
        setCatalog(s);
        setSelected(s[0]);
      })
      .catch((e) => setError(e.message));
    fetchJson("legacy-results.json")
      .then(setLegacy)
      .catch(() => {});
    fetchJson("development-controls.json")
      .then(setControls)
      .catch(() => {});
    fetchJson("confirm-results.json")
      .then(setReport)
      .catch(() => setReport(null));
    return () => client.current?.dispose();
  }, []);
  useEffect(() => {
    if (mission && worlds.length) {
      try {
        sessionStorage.setItem(
          "adrift-mission-v2",
          JSON.stringify({
            caseId: mission.id,
            sha256: mission.sha256,
            budget: activeBudget,
            policy: worlds[0].policy,
            worlds,
            view,
            hour,
            history: history.current,
          }, (key, value) => key === "weights" ? undefined : value),
        );
      } catch {
        /* Storage quotas do not interrupt a mission. */
      }
    }
  }, [mission, worlds, view, hour, activeBudget]);
  const doWork = async (action: () => Promise<void>) => {
    if (guard.current) return;
    guard.current = true;
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError(String(e));
      setPlaying(false);
    } finally {
      guard.current = false;
      setBusy(false);
    }
  };
  const decide = async (w: World) => ({
    ...w,
    decision: await client.current!.send<Decision | null>({
      op: "decide",
      key: w.key,
    }),
  });
  const initWorld = async (
    key: string,
    policyName: string,
    representation: string,
    cloud: Float32Array,
    c: Case,
    travel = activeBudget,
  ) => {
    const snapshot = await client.current!.send<Snapshot>({
      op: "init",
      key,
      paths: cloud,
      policy: policyName,
      representation,
      config: { budget: travel },
      seed: c.seed,
    });
    return decide({
      key,
      policy: policyName,
      representation,
      snapshot,
      decision: null,
    });
  };
  const loadCase = async (s: Scenario) => {
    const c = await fetchJson<Case>((s as Scenario & { file: string }).file);
    const response = await fetch(BASE + c.pathsFile);
    if (!response.ok) throw Error("Forecast unavailable");
    const raw = await response.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", raw);
    if (
      Array.from(new Uint8Array(digest), (x) =>
        x.toString(16).padStart(2, "0"),
      ).join("") !== c.sha256
    )
      throw Error("Forecast checksum mismatch");
    const cloud = new Float32Array(raw);
    if (cloud.length !== c.particles * 72)
      throw Error("Invalid forecast shape");
    return { c, cloud };
  };
  const resume = () =>
    doWork(async () => {
      const saved = JSON.parse(
        savedMission() || "null",
      );
      if (!saved) throw Error("No saved mission");
      const scenario = catalog.find((s) => s.id === saved.caseId);
      if (!scenario)
        throw Error("Saved scenario unavailable after release update");
      const { c, cloud } = await loadCase(scenario);
      if (c.sha256 !== saved.sha256)
        throw Error("Saved forecast belongs to a different release");
      const restored: World[] = [];
      for (const w of saved.worlds as World[]) {
        await client.current!.send({
          op: "init",
          key: w.key,
          paths: cloud,
          policy: w.policy,
          representation: w.representation,
          config: { budget: saved.budget },
          seed: c.seed,
        });
        const snapshot = await client.current!.send<Snapshot>({
          op: "restore",
          key: w.key,
          snapshot: w.snapshot,
        });
        restored.push(await decide({ ...w, snapshot }));
      }
      setMission(c);
      setPaths(cloud);
      setWorlds(restored);
      setSelected(scenario);
      setBudget(saved.budget);
      setActiveBudget(saved.budget);
      setAnswer(undefined);
      setPolicy(saved.policy);
      history.current = saved.history;
      setHour(saved.hour);
      setView(restored.length === 2 ? "Parallel" : "Mission");
      setReset((x) => x + 1);
    });
  const begin = () =>
    doWork(async () => {
      if (!selected) return;
      const { c, cloud } = await loadCase(selected);
      const a = await initWorld("a", policy, "coherent", cloud, c, budget);
      setActiveBudget(budget);
      setMission(c);
      setPaths(cloud);
      setWorlds([a]);
      history.current = [[a]];
      setHour(25);
      setAnswer(undefined);
      setView("Mission");
      setReset((x) => x + 1);
    });
  const parallel = () =>
    doWork(async () => {
      if (!mission || !paths || !worlds[0]) return;
      setPlaying(false);
      const a = await initWorld("a", worlds[0].policy, "coherent", paths, mission),
        b = await initWorld("b", worlds[0].policy, "independent", paths, mission);
      setAnswer(undefined);
      setWorlds([a, b]);
      history.current = [[a, b]];
      setHour(25);
      setView("Parallel");
      setReset((x) => x + 1);
    });
  const step = () =>
    doWork(async () => {
      if (!mission || worlds.some((w) => w.snapshot.step >= 12 || w.truth))
        return;
      const updated: World[] = [];
      try {
        for (const w of worlds) {
          let selectedAnswer: 0 | 1 | undefined;
          if (w.decision?.action === "query") {
            selectedAnswer = answer;
            if (selectedAnswer === undefined) {
              const d = w.decision as { normal: Point; threshold: number };
              const truePoint = mission.truth[24 + w.snapshot.step];
              const correct =
                truePoint[0] * d.normal[0] + truePoint[1] * d.normal[1] >=
                d.threshold;
              const random =
                (Math.imul(mission.seed + 1 + w.snapshot.step, 2654435761) >>>
                  0) /
                4294967296;
              selectedAnswer = (random < 0.85 ? correct : !correct) ? 1 : 0;
            }
          }
          const snapshot = await client.current!.send<Snapshot>({
            op: "apply",
            key: w.key,
            decision: w.decision,
            answer: selectedAnswer,
          });
          updated.push(await decide({ ...w, snapshot }));
        }
      } catch (e) {
        for (const w of worlds)
          await client.current!.send({
            op: "restore",
            key: w.key,
            snapshot: w.snapshot,
          });
        throw e;
      }
      setWorlds(updated);
      history.current.push(updated);
      setAnswer(undefined);
      setHour(Math.min(36, 25 + updated[0].snapshot.step));
      if (updated[0].snapshot.step === 12) setPlaying(false);
    });
  useEffect(() => {
    if (!playing || busy) return;
    const timer = window.setTimeout(step, 500);
    return () => clearTimeout(timer);
  }, [playing, busy, worlds]);
  const rewind = () =>
    doWork(async () => {
      setPlaying(false);
      if (history.current.length < 2) return;
      const prev = history.current.at(-2)!;
      const restored: World[] = [];
      for (const w of prev) {
        const snapshot = await client.current!.send<Snapshot>({
          op: "restore",
          key: w.key,
          snapshot: w.snapshot,
        });
        restored.push(await decide({ ...w, snapshot }));
      }
      history.current.pop();
      setAnswer(undefined);
      setWorlds(restored);
      setView(restored.length === 2 ? "Parallel" : "Mission");
      setHour(25 + prev[0].snapshot.step);
    });
  const reveal = () => {
    if (mission) {
      setPlaying(false);
      setWorlds((ws) => ws.map((w) => ({ ...w, truth: mission.truth })));
    }
  };
  const branch = () =>
    doWork(async () => {
      if (!mission || worlds.length !== 1 || !paths) return;
      const w = worlds[0];
      if (w.truth || w.decision?.action !== "query") return;
      setPlaying(false);
      const b = await initWorld(
        "b",
        w.policy,
        w.representation,
        paths,
        mission,
      );
      await client.current!.send({
        op: "restore",
        key: "b",
        snapshot: w.snapshot,
      });
      const aSnap = await client.current!.send<Snapshot>({
        op: "apply",
        key: "a",
        decision: w.decision,
        answer: 0,
      });
      const bSnap = await client.current!.send<Snapshot>({
        op: "apply",
        key: "b",
        decision: w.decision,
        answer: 1,
      });
      const next = [
        await decide({ ...w, snapshot: aSnap }),
        await decide({ ...b, snapshot: bSnap }),
      ];
      setWorlds(next);
      history.current.push(next);
      setAnswer(undefined);
      setHour(25 + next[0].snapshot.step);
      setView("Parallel");
    });
  const visual = useMemo<VisualState[]>(
    () =>
      worlds.map((w) => ({
        step: w.snapshot.step,
        route: w.snapshot.route,
        weights: w.snapshot.weights,
        truth: w.truth,
        query: w.decision?.action === "query" ? (w.decision as any) : undefined,
      })),
    [worlds],
  );
  const nav = (v: string) => {
    if (busy) return;
    setPlaying(false);
    if (v === "Parallel" && worlds.length < 2) parallel();
    else if (v === "Mission" && worlds.length === 2) setView("Parallel");
    else if (v === "Mission" && !mission) begin();
    else setView(v);
  };
  const a = worlds[0],
    q = a?.decision?.action === "query" ? (a.decision as any) : null;
  return (
    <div className="shell2">
      <header className="header2">
        <div className="identity">
          <Waves size={29} />
          <div>
            ADRIFT <small>OCEAN RESEARCH / 2.0</small>
          </div>
        </div>
        <nav>
          {[
            ["Observatory", Globe2],
            ["Mission", Compass],
            ["Parallel", GitBranch],
            ["Research", Activity],
          ].map(([name, Icon]) => {
            const N = name as string,
              I = Icon as typeof Globe2;
            return (
              <button
                key={N}
                disabled={busy || (N === "Parallel" && !mission)}
                className={view === N ? "active2" : ""}
                onClick={() => nav(N)}
              >
                <I size={16} />
                {N}
              </button>
            );
          })}
        </nav>
        <a href="recover.html">Recover a buoy</a>
        <a href="live.html">Live forecasts</a>
        <span className="badge2">
          <i /> HISTORICAL SIMULATION
        </span>
      </header>
      {error && (
        <div role="alert" className="error2">
          {error}
        </div>
      )}
      {view === "Observatory" && (
        <main className="observatory2">
          <aside className="intro2">
            <p className="kicker2">LAGRANGIAN DRIFT / RESEARCH INSTRUMENT</p>
            <h1>
              The ocean
              <br />
              has many
              <br />
              <em>possible futures.</em>
            </h1>
            <p>
              Explore recorded buoy trajectories. Follow the uncertainty, plan a
              search, and test the value of one additional observation.
            </p>
            <div className="stat2">
              <strong>54.5M</strong>
              <small>VALIDATED HISTORICAL FIXES · V1 ARCHIVE</small>
            </div>
            <div className="stat2">
              <strong>36h</strong>
              <small>PROBABILISTIC FORECAST</small>
            </div>
            <a href="https://github.com/youssef061204/ADRIFT">
              Source and research ↗
            </a>
          </aside>
          <section className="globe2">
            <Globe
              scenarios={catalog}
              selected={selected}
              onSelect={setSelected}
            />
            <div className="maplabel2">
              GLOBAL OBSERVATORY <span>DRAG TO ORBIT</span>
            </div>
          </section>
          <aside className="config2">
            <div className="kicker2">MISSION CONFIGURATION</div>
            <h2>Choose a trajectory</h2>
            <label>
              Historical buoy
              <select
                aria-label="Historical buoy"
                value={selected?.id || ""}
                onChange={(e) =>
                  setSelected(catalog.find((s) => s.id === e.target.value))
                }
              >
                {catalog.map((s) => (
                  <option key={s.id} value={s.id}>
                    WMO {s.wmo} · {clock(s.time).slice(0, 10)}
                  </option>
                ))}
              </select>
            </label>
            {selected && (
              <div className="coord2">
                <Target size={18} />
                <span>
                  {selected.lat.toFixed(3)}° / {selected.lon.toFixed(3)}°
                  <small>{clock(selected.time)}</small>
                </span>
              </div>
            )}
            <label>
              Search policy
              <select
                value={policy}
                onChange={(e) => setPolicy(e.target.value)}
              >
                {Object.entries(labels).map(([k, v]) => (
                  <option value={k} key={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Maximum travel
              <select
                value={budget}
                onChange={(e) => setBudget(+e.target.value)}
              >
                {[48, 72, 96].map((b) => (
                  <option key={b}>{b}</option>
                ))}
              </select>
            </label>
            <p>
              24-hour blackout. Twelve sensing opportunities. A noisy
              directional query consumes one opportunity.
            </p>
            <button
              className="primary2"
              onClick={begin}
              disabled={busy || !selected}
            >
              {busy ? "Initializing…" : "Initialize mission"}
              <ArrowRight size={17} />
            </button>
            {savedMission() && (
              <button onClick={resume} disabled={busy || !catalog.length}>
                <RotateCcw size={16} /> Resume saved mission
              </button>
            )}
            <a href={BASE + "NOTICE.txt"}>Data attribution</a>
          </aside>
        </main>
      )}
      {(view === "Mission" || view === "Parallel") && a && mission && paths && (
        <main className="mission2">
          <div className="missionhead2">
            <div>
              <div className="kicker2">
                WMO {mission.wmo} / {mission.model.toUpperCase()} FORECAST
              </div>
              <h1>
                {view === "Parallel"
                  ? "Counterfactual worlds"
                  : "Probability Ocean"}
              </h1>
            </div>
            <div className="clock2">
              {clock(mission.time + (24 + a.snapshot.step) * 3600)}
              <small>SIMULATED SEARCH CLOCK</small>
            </div>
            <button onClick={() => nav("Observatory")}>
              <ArrowLeft size={15} /> New mission
            </button>
          </div>
          <section className="missionbody2">
            <div className="canvaspanel2">
              <div className="canvashead2">
                {worlds.map((w) => (
                  <div key={w.key}>
                    <span className="kicker2">
                      WORLD {w.key.toUpperCase()} /{" "}
                      {w.representation.toUpperCase()}
                    </span>
                    <strong>{labels[w.policy] || w.policy}</strong>
                    {w.snapshot.events.some((e) => e.action === "query") && (
                      <span>
                        Directional answer{" "}
                        {
                          w.snapshot.events.find((e) => e.action === "query")
                            ?.answer
                        }
                      </span>
                    )}
                    <span>
                      {pct(w.snapshot.expected)} modeled detection ·{" "}
                      {w.snapshot.spent_km.toFixed(1)} km
                    </span>
                    {w.truth && (
                      <strong className="truthscore2">
                        Archived detection on route {pct(revealedScore(w, mission))}
                      </strong>
                    )}
                  </div>
                ))}
                <div className="viewtools2">
                  <button
                    title="Toggle overhead"
                    onClick={() => setTop((v) => !v)}
                  >
                    <Layers size={17} />
                  </button>
                  <button
                    title="Reset view"
                    onClick={() => setReset((v) => v + 1)}
                  >
                    <RotateCcw size={17} />
                  </button>
                </div>
              </div>
              <Probability
                paths={paths}
                history={mission.history}
                worlds={visual}
                hour={hour}
                top={top}
                reset={reset}
              />
              <div className="canvaslegend2">
                <span>
                  <i className="cyan2" /> Recorded history
                </span>
                <span>
                  <i className="amber2" /> Forecast and probability slice
                </span>
                <span>
                  <i className="white2" /> Vessel route
                </span>
                {a.truth && (
                  <span>
                    <i className="green2" /> Archived truth
                  </span>
                )}
              </div>
            </div>
            <aside className="inspector2">
              <div className="kicker2">{worlds.length === 2 ? "WORLD A / " : ""}DECISION TELEMETRY</div>
              <div className="stat2">
                <strong>
                  {a.snapshot.step}
                  <sub> / 12</sub>
                </strong>
                <small>SENSING OPPORTUNITIES USED</small>
              </div>
              <div className="stat2">
                <strong>
                  {a.snapshot.remaining_km.toFixed(1)}
                  <sub> km</sub>
                </strong>
                <small>TRAVEL AVAILABLE</small>
              </div>
              <div className="stat2">
                <strong>{Math.round(a.snapshot.effective_particles)}</strong>
                <small>EFFECTIVE PARTICLES / {mission.particles}</small>
              </div>
              <h3>
                {q ? "Request directional information" : "Next search action"}
              </h3>
              {q ? (
                <>
                  <p>
                    Query consumes one hour. Sensor reliability 85%. Compare the
                    possible answers.
                  </p>
                  <div className="querybar2">
                    <span style={{ width: pct(1 - q.answer_probability) }} />
                    <span style={{ width: pct(q.answer_probability) }} />
                  </div>
                  <p>
                    Estimated answer 1 · {pct(q.answer_probability)}
                    <br />
                    Value vs scan · {(100 * q.voi).toFixed(2)} pp
                  </p>
                  <button
                    onClick={branch}
                    disabled={busy || !!a.truth || worlds.length !== 1}
                  >
                    <GitBranch size={16} /> Branch both answers
                  </button>
                  <label>
                    Hypothetical answer
                    <select
                      value={answer === undefined ? "auto" : answer}
                      onChange={(e) =>
                        setAnswer(
                          e.target.value === "auto"
                            ? undefined
                            : (+e.target.value as 0 | 1),
                        )
                      }
                    >
                      <option value="auto">Simulate recorded buoy</option>
                      <option value="0">Answer 0</option>
                      <option value="1">Answer 1</option>
                    </select>
                  </label>
                </>
              ) : a.decision ? (
                <p>
                  Scan waypoint{" "}
                  {(a.decision as any).point
                    .map((x: number) => x.toFixed(1))
                    .join(", ")}{" "}
                  km
                  <br />
                  Finite-horizon gain · {pct((a.decision as any).gain || 0)}
                </p>
              ) : (
                <p>Search complete.</p>
              )}
              {mission.wind && mission.wind_mask?.[hour - 1] && (
                <div className="wind2">
                  <div className="kicker2">ARCHIVED GFS WIND · +{hour}h</div>
                  <strong>
                    {Math.hypot(...mission.wind[hour - 1]).toFixed(1)} m/s
                  </strong>
                  <p>
                    East {mission.wind[hour - 1][0].toFixed(1)} · North{" "}
                    {mission.wind[hour - 1][1].toFixed(1)} m/s
                  </p>
                </div>
              )}
              <p className="fine2">
                Scores follow this route and its selected answer. Scans assume
                misses. Detection and directional sensing are simulated.
              </p>
            </aside>
          </section>
          <section className="timeline2">
            <div className="controls2">
              <button
                onClick={() => setPlaying((v) => !v)}
                disabled={busy || a.snapshot.step >= 12 || !!a.truth}
              >
                {playing ? <Pause size={16} /> : <Play size={16} />}
                {playing ? "Pause" : "Play"}
              </button>
              <button
                onClick={step}
                disabled={busy || a.snapshot.step >= 12 || !!a.truth}
              >
                <ArrowRight size={16} /> Next action
              </button>
              <button
                onClick={rewind}
                disabled={busy || history.current.length < 2}
              >
                <RotateCcw size={16} /> Rewind
              </button>
              <button onClick={reveal} disabled={busy || !!a.truth}>
                <Eye size={16} /> Reveal truth
              </button>
              <button disabled={busy} onClick={parallel}>
                <GitBranch size={16} /> Compare independence
              </button>
            </div>
            <label className="slice2">
              Forecast time slice <strong>+{hour}h</strong>
              <input
                aria-label="Forecast time slice"
                type="range"
                min="1"
                max="36"
                value={hour}
                onChange={(e) => setHour(+e.target.value)}
              />
            </label>
            <div className="marks2">
              {Array.from({ length: 12 }, (_, i) => (
                <span key={i} className={i < a.snapshot.step ? "passed2" : ""}>
                  {25 + i}
                </span>
              ))}
            </div>
          </section>
        </main>
      )}
      {view === "Research" && (
        <main className="research2">
          <p className="kicker2">RESEARCH / REPRODUCIBLE EVIDENCE</p>
          <h1>Research laboratory</h1>
          <p>
            Recorded trajectories, probabilistic forecasts and simulated
            observations. Policy comparisons use identical resource caps.
          </p>
          {report === null && <p role="alert">Study results unavailable.</p>}
          {report && (
            <>
              <div className="reporthero2">
                <div>
                  <small>PRIMARY ADAPTIVE − FIXED QUERY</small>
                  <strong>{(report.primary.mean * 100).toFixed(2)} pp</strong>
                  <p>
                    95% interval {(report.primary.low * 100).toFixed(2)} to{" "}
                    {(report.primary.high * 100).toFixed(2)} pp
                  </p>
                </div>
                <div>
                  <small>{report.split.toUpperCase()} SCENARIOS</small>
                  <strong>{report.count}</strong>
                </div>
                <div>
                  <small>ARCHIVED WIND COVERAGE</small>
                  <strong>{pct(report.wind_coverage)}</strong>
                </div>
              </div>
              <p>
                The January to March sample used two hash passes instead of the
                single pass described in the protocol. Entropy and random
                scheduling scored similarly to adaptive search. The partial
                April interval includes zero.{" "}
                <a href="https://github.com/youssef061204/ADRIFT/blob/main/docs/REVIEW.md">
                  Read the independent review
                </a>
              </p>
              <h2>Search outcomes</h2>
              <div className="bars2">
                {Object.entries(report.planning).map(
                  ([name, m]: [string, any]) => (
                    <div key={name}>
                      <span>{name.replaceAll("_", " ")}</span>
                      <div>
                        <i style={{ width: pct(m.mean) }} />
                      </div>
                      <b>
                        {pct(m.mean)} · {pct(m.low)}–{pct(m.high)}
                      </b>
                      <small>
                        {report.actual_cost?.[name]?.expected_km.toFixed(1)} km
                        expected travel
                      </small>
                    </div>
                  ),
                )}
              </div>
              <h2>Forecast validation</h2>
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>ADE (km)</th>
                    <th>FDE (km)</th>
                    <th>Full-path energy</th>
                    <th>90% coverage</th>
                    <th>90% area (km²)</th>
                    <th>Variogram</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.models).map(
                    ([name, m]: [string, any]) => (
                      <tr key={name}>
                        <td>{name}</td>
                        <td>{m.ade.toFixed(2)}</td>
                        <td>{m.fde.toFixed(2)}</td>
                        <td>{m.full_energy.toFixed(2)}</td>
                        <td>{pct(m.coverage90)}</td>
                        <td>{m.area90.toFixed(1)}</td>
                        <td>{m.variogram.toFixed(2)}</td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </>
          )}
          <Frontier controls={controls} />
          {legacy && (
            <section className="legacy2">
              <h2>Historical ADRIFT 1.0 benchmark</h2>
              <p>
                512 cases. Coherent search outperformed shuffled by{" "}
                {(legacy.delta.mean * 100).toFixed(2)} percentage points under a
                common maximum budget. The later equal-distance comparison found
                no clear advantage.
              </p>
            </section>
          )}
          <a href="https://github.com/youssef061204/ADRIFT">
            Complete protocol, model artifacts and verification ↗
          </a>
        </main>
      )}
      <footer className="footer2">
        <span>ADRIFT / EDUCATIONAL RESEARCH</span>
        <span>GDP OBSERVATIONS · ARCHIVED FORECASTS · SIMULATED SENSOR</span>
        <a href={BASE + "NOTICE.txt"}>Sources & attribution</a>
      </footer>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

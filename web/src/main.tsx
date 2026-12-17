import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowDownRight,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Check,
  CircleDot,
  Clock,
  Compass,
  Crosshair,
  Database,
  Eye,
  FastForward,
  GitBranch,
  Globe2,
  Layers,
  LocateFixed,
  Map,
  Pause,
  Play,
  RotateCcw,
  ScanLine,
  Ship,
  SkipForward,
  SquareStack,
  Target,
  Waves,
} from "lucide-react";
import {
  api,
  trajectories,
  fmt,
  pct,
  strategies,
  models,
  utc,
  type Scenario,
  type State,
  type Point,
  type Experiment,
} from "./api";
import { Globe, Field } from "./Scene";
import "./style.css";
type Mission = { state: State; bits: Float32Array };
function App() {
  const [tab, setTab] = useState("Observatory");
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [selected, setSelected] = useState<Scenario>();
  const [strategy, setStrategy] = useState("coherent");
  const [model, setModel] = useState("physics");
  const [main, setMain] = useState<Mission>();
  const [rival, setRival] = useState<Mission>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [manual, setManual] = useState(false);
  const [top, setTop] = useState(false);
  const [zoom, setZoom] = useState(0);
  const [rewind, setRewind] = useState(0);
  const [other, setOther] = useState("shuffled");
  const [experiments, setExperiments] = useState<Experiment>();
  useEffect(() => {
    api<Scenario[]>("/scenarios")
      .then((s) => {
        setScenarios(s);
        setSelected(s[0]);
      })
      .catch((e) => setError(e.message));
  }, []);
  const run = async (fn: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await fn();
    } catch (e) {
      setError(String(e));
      setPlaying(false);
    } finally {
      setBusy(false);
    }
  };
  const create = async (s: string) => {
    const state = await api<State>("/missions", {
      scenario: selected?.id,
      strategy: s,
      model,
    });
    return { state, bits: await trajectories(state.id) };
  };
  const launch = () =>
    run(async () => {
      setMain(await create(strategy));
      setRival(undefined);
      setRewind(0);
      setPlaying(false);
      setTab("Mission Control");
    });
  const step = (p?: Point) =>
    run(async () => {
      if (!main || main.state.step >= 12 || main.state.truth) return;
      const next = async (m: Mission) => ({
        ...m,
        state: await api<State>(`/missions/${m.state.id}/actions`, {
          action: "step",
          point: p,
          step: m.state.step,
        }),
      });
      const m = await next(main);
      setMain(m);
      setRewind(m.state.step);
      if (tab === "Parallel Worlds" && rival) {
        const updated = {
          ...rival,
          state: await api<State>(`/missions/${rival.state.id}/actions`, {
            action: "step",
            step: rival.state.step,
          }),
        };
        setRival(updated);
      }
      if (m.state.step === 12 || m.state.truth) setPlaying(false);
      setManual(false);
    });
  useEffect(() => {
    if (playing && !busy) {
      const timer = setTimeout(() => step(), 650);
      return () => clearTimeout(timer);
    }
  }, [playing, busy, main?.state.step]);
  const reveal = () =>
    run(async () => {
      setPlaying(false);
      if (!main) return;
      const revealOne = async (m: Mission) => ({
        ...m,
        state: await api<State>(`/missions/${m.state.id}/actions`, {
          action: "reveal",
          step: m.state.step,
        }),
      });
      setMain(await revealOne(main));
      if (tab === "Parallel Worlds" && rival && !rival.state.truth)
        setRival(await revealOne(rival));
    });
  const fork = (s?: string) =>
    run(async () => {
      if (!main) return;
      const state = await api<State>(`/missions/${main.state.id}/fork`, {
        step: rewind,
        strategy: s,
      });
      setMain({ state, bits: await trajectories(state.id) });
      setRewind(state.step);
      setRival(undefined);
      setTab("Mission Control");
    });
  const openParallel = () =>
    run(async () => {
      if (!main) {
        if (!selected) return;
        const a = await create(strategy);
        setMain(a);
        setRival(await create(other));
        setTab("Parallel Worlds");
        return;
      }
      const state = await api<State>(`/missions/${main.state.id}/fork`, {
        step: 0,
        strategy: other,
      });
      let m = { state, bits: await trajectories(state.id) };
      for (let i = 0; i < main.state.step; i++)
        m = {
          ...m,
          state: await api<State>(`/missions/${m.state.id}/actions`, {
            action: "step",
            step: m.state.step,
          }),
        };
      if (main.state.truth && !m.state.truth)
        m = {
          ...m,
          state: await api<State>(`/missions/${m.state.id}/actions`, {
            action: "reveal",
            step: m.state.step,
          }),
        };
      setRival(m);
      setTab("Parallel Worlds");
    });
  const openLab = () => {
    setPlaying(false);
    setTab("Research Lab");
    run(async () => setExperiments(await api<Experiment>("/experiments")));
  };
  const state = main?.state;
  const scenario = state
    ? scenarios.find((s) => s.id === state.scenario)
    : selected;
  const confidence = state
    ? 1 / state.weights.reduce((a, b) => a + b * b, 0)
    : 0;
  const sortedWeights = state ? [...state.weights].sort((a, b) => a - b) : [];
  const select = (s: Scenario) => {
    setSelected(s);
  };
  const nav = (name: string) => {
    setPlaying(false);
    if (name === "Parallel Worlds") {
      openParallel();
    } else if (name === "Research Lab") openLab();
    else if (name === "Mission Control" && !main) launch();
    else setTab(name);
  };
  const control = (
    <>
      <button
        className="icon-btn"
        aria-label={playing ? "Pause" : "Play"}
        onClick={() => setPlaying(!playing)}
        disabled={(!playing && busy) || state?.step === 12 || !!state?.truth}
      >
        {playing ? <Pause size={16} /> : <Play size={16} />}
      </button>
      <button
        className="btn small"
        onClick={() => step()}
        disabled={busy || state?.step === 12 || !!state?.truth}
      >
        <SkipForward size={15} /> Step +1h
      </button>
      <button
        className={"btn small " + (manual ? "active" : "")}
        onClick={() => {
          setPlaying(false);
          setManual(!manual);
        }}
        disabled={
          busy ||
          state?.step === 12 ||
          !!state?.truth ||
          tab === "Parallel Worlds"
        }
      >
        <Crosshair size={15} /> Waypoint
      </button>
      <button
        className="btn small"
        onClick={reveal}
        disabled={busy || !!state?.truth}
      >
        <Eye size={15} /> Reveal
      </button>
    </>
  );
  const field = (m: Mission, label?: string) => (
    <div className="field-panel">
      <div className="field-top">
        <div>
          <div className="eyebrow">
            {label || "LIVE INFERENCE"} <span className="live-dot" />
          </div>
          <h2>
            {label
              ? strategies[m.state.strategy]
              : "Trajectory probability field"}
          </h2>
          <div className="small-muted">
            {Math.ceil(
              m.state.particles /
                Math.max(1, Math.floor(m.state.particles / 650)),
            )}{" "}
            rendered paths / {m.state.particles.toLocaleString()} particles ·
            36h horizon
          </div>
        </div>
        <div className="field-views">
          <button
            className={"icon-btn " + (!top ? "active" : "")}
            title="3D perspective"
            onClick={() => setTop(false)}
          >
            <Layers size={17} />
          </button>
          <button
            className={"icon-btn " + (top ? "active" : "")}
            title="Overhead view"
            onClick={() => setTop(true)}
          >
            <Map size={17} />
          </button>
          <button
            className="icon-btn"
            title="Reset view"
            onClick={() => {
              setTop(false);
              setZoom((z) => z + 1);
            }}
          >
            <LocateFixed size={17} />
          </button>
        </div>
      </div>
      <Field
        state={m.state}
        particles={m.bits}
        manual={manual && tab !== "Parallel Worlds"}
        onWaypoint={(p) => {
          const v = m.state.route.at(-1)!;
          if (Math.hypot(p[0] - v[0], p[1] - v[1]) > 8) {
            setError("Waypoint must be within 8 km of the vessel.");
            return;
          }
          step(p);
        }}
        top={top}
        zoomKey={zoom}
      />
      <div className="axis">
        <span>↑ FUTURE / HOURS</span>
        <span>+36h</span>
        <span>+24h</span>
        <span>+12h</span>
        <span>LAST FIX</span>
      </div>
      <div className="field-legend">
        <span>
          <i className="cyan" /> Observed drift
        </span>
        <span>
          <i className="amber" /> Forecast posterior
        </span>
        <span>
          <i className="white" /> Search route
        </span>
        {m.state.truth && (
          <span>
            <i className="green" /> Revealed drift
          </span>
        )}
      </div>
      <div className="canvas-hint">
        {manual
          ? "CLICK THE SEA PLANE TO SET WAYPOINT"
          : "DRAG TO ORBIT · SCROLL TO ZOOM"}
      </div>
      <div className="compass">
        <Compass size={34} strokeWidth={1} />
        <span>N</span>
      </div>
    </div>
  );
  return (
    <div className="app">
      <header>
        <div className="brand">
          <div className="brand-mark">
            <Waves size={27} strokeWidth={1.6} />
            <i />
          </div>
          <div>
            ADRIFT<span>OCEAN SEARCH INTELLIGENCE</span>
          </div>
        </div>
        <nav>
          {[
            ["Observatory", Globe2],
            ["Mission Control", Crosshair],
            ["Parallel Worlds", SquareStack],
            ["Research Lab", Activity],
          ].map(([n, Icon]) => {
            const I = Icon as typeof Globe2;
            return (
              <button
                key={String(n)}
                className={tab === n ? "nav-active" : ""}
                disabled={busy}
                onClick={() => nav(String(n))}
              >
                <I size={16} />
                {String(n)}
              </button>
            );
          })}
        </nav>
        <div className="header-right">
          <span className="live-dot" /> {busy ? "PROCESSING" : "SYSTEM ONLINE"}
          <span className="badge">UTC</span>
        </div>
      </header>
      {error && (
        <div role="alert" className="error">
          {error}
          <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}
      {tab === "Observatory" && (
        <main className="observatory">
          <aside className="intro">
            <div className="eyebrow">
              <span className="live-dot" /> GLOBAL OBSERVATORY
            </div>
            <h1>
              Where the
              <br />
              ocean takes us<span className="accent">.</span>
            </h1>
            <p>
              Follow the real drift of ocean buoys. Forecast their future
              trajectories and design a probabilistic search mission.
            </p>
            <div className="intro-stats">
              <div>
                <span>MISSION SCENARIOS</span>
                <strong>{scenarios.length || "—"}</strong>
              </div>
              <div>
                <span>FORECAST HORIZON</span>
                <strong>
                  36<span> h</span>
                </strong>
              </div>
            </div>
            <div className="source">
              <Database size={18} />
              <div>
                NOAA Global Drifter Program
                <small>Historical observations · Real ocean trajectories</small>
              </div>
            </div>
            <button
              className="primary"
              onClick={launch}
              disabled={!selected || busy}
            >
              Initialize search mission <ArrowUpRight size={19} />
            </button>
            <div className="tiny">
              Select a historical drifter to begin an experiment.
            </div>
          </aside>
          <section className="globe-panel">
            <div className="globe-caption">
              <div className="eyebrow">GLOBAL DRIFTER NETWORK</div>
              <h2>Earth observation</h2>
              <span>Drag globe · Double-click a drifter</span>
            </div>
            <Globe
              scenarios={scenarios}
              selected={selected}
              onSelect={select}
            />
            <div className="globe-bottom">
              <div>
                <span className="live-dot" /> HISTORICAL BUOY TRACKS
              </div>
              <span>WGS84 / EPSG:4326</span>
            </div>
          </section>
          <aside className="scenario-side">
            <div className="eyebrow">01 / CONFIGURE MISSION</div>
            <h2>Search initialization</h2>
            <label>
              Historical drifter
              <select
                value={selected?.id || ""}
                onChange={(e) =>
                  setSelected(scenarios.find((s) => s.id === e.target.value))
                }
              >
                {scenarios.map((s) => (
                  <option value={s.id} key={s.id}>
                    WMO {s.wmo} · {utc(s.time).slice(0, 10)}
                  </option>
                ))}
              </select>
            </label>
            {selected && (
              <div className="coordinate-card">
                <div className="coord">
                  <Target size={18} />
                  <span>LAST KNOWN LOCATION</span>
                </div>
                <strong>
                  {Math.abs(selected.lat).toFixed(3)}°{" "}
                  {selected.lat >= 0 ? "N" : "S"}
                </strong>
                <strong>
                  {Math.abs(selected.lon).toFixed(3)}°{" "}
                  {selected.lon >= 0 ? "E" : "W"}
                </strong>
                <small>{utc(selected.time)}</small>
              </div>
            )}
            <label>
              Forecast model
              <select value={model} onChange={(e) => setModel(e.target.value)}>
                {Object.entries(models).map(([k, v]) => (
                  <option value={k} key={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Search strategy
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
              >
                {Object.entries(strategies).map(([k, v]) => (
                  <option value={k} key={k}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <div className="method">
              <ScanLine size={19} />
              <div>
                Search simulation
                <small>
                  24h delay · 12 hourly scans · 8 km vessel range per scan
                </small>
              </div>
            </div>
          </aside>
        </main>
      )}
      {(tab === "Mission Control" || tab === "Parallel Worlds") &&
        state &&
        scenario &&
        main && (
          <main className="mission">
            <section className="mission-head">
              <div>
                <div className="eyebrow">
                  <span className="live-dot" /> ACTIVE SEARCH EXPERIMENT /{" "}
                  {state.id.slice(0, 8).toUpperCase()}
                </div>
                <h1>
                  {tab === "Parallel Worlds"
                    ? "Parallel Worlds"
                    : "Mission Control"}{" "}
                  <span className="heading-tag">WMO {scenario.wmo}</span>
                </h1>
              </div>
              <div className="mission-time">
                <Clock size={17} />
                <div>
                  <span>SIMULATION CLOCK</span>
                  <strong>
                    {utc(scenario.time + (24 + state.step) * 3600)}
                  </strong>
                </div>
              </div>
              <button className="btn" onClick={() => setTab("Observatory")}>
                <ArrowLeft size={15} /> New mission
              </button>
            </section>
            <div className="metrics">
              <Metric
                title="EXPECTED DETECTION"
                value={pct(state.expected)}
                sub="Cumulative model detection"
              />
              <Metric
                title="SEARCH ELAPSED"
                value={`${state.step} / 12h`}
                sub={`Scan ${state.step} of 12`}
              />
              <Metric
                title="EFFECTIVE PARTICLES"
                value={Math.round(confidence).toLocaleString()}
                sub={`of ${state.particles.toLocaleString()} particles`}
              />
              <Metric
                title="REVEALED SCORE"
                value={pct(state.score)}
                sub={
                  state.truth
                    ? "Historical truth visible"
                    : "Historical truth withheld"
                }
              />
            </div>
            <div
              className={
                "mission-grid " + (tab === "Parallel Worlds" ? "parallel" : "")
              }
            >
              {field(
                main,
                tab === "Parallel Worlds" ? "WORLD A / CONTROL" : undefined,
              )}
              {tab === "Parallel Worlds" && rival ? (
                field(rival, "WORLD B / COUNTERFACTUAL")
              ) : (
                <aside className="mission-side">
                  <div className="panel">
                    <div className="eyebrow">SEARCH POLICY</div>
                    <h3>{strategies[state.strategy]}</h3>
                    <div className="subline">{models[state.model]}</div>
                    <div className="information">
                      <Ship size={17} />
                      <span>Vessel position</span>
                      <b>
                        {fmt(state.route.at(-1)![0])},{" "}
                        {fmt(state.route.at(-1)![1])} km
                      </b>
                    </div>
                    <div className="information">
                      <CircleDot size={17} />
                      <span>Sensor scale</span>
                      <b>2 km · 0.85 peak</b>
                    </div>
                  </div>
                  <div className="panel candidates">
                    <div className="eyebrow">NEXT SCAN CANDIDATES</div>
                    <h3>Ranked waypoints</h3>
                    {state.candidates.slice(0, 5).map((c, i) => (
                      <div className="candidate" key={i}>
                        <span className="rank">
                          {String(i + 1).padStart(2, "0")}
                        </span>
                        <div>
                          <b>
                            {fmt(c.point[0])} E, {fmt(c.point[1])} N
                          </b>
                          <small>
                            <i
                              style={{
                                width: `${state.candidates[0].gain ? (c.gain / state.candidates[0].gain) * 100 : 0}%`,
                              }}
                            />
                          </small>
                        </div>
                        <strong>{pct(c.gain)}</strong>
                      </div>
                    ))}
                  </div>
                  <div className="panel posterior">
                    <div className="eyebrow">BELIEF UPDATE</div>
                    <h3>Posterior weights</h3>
                    <div className="histogram">
                      {Array.from({ length: 30 }, (_, i) => {
                        let a =
                          sortedWeights[
                            Math.floor((i * sortedWeights.length) / 30)
                          ] || 0;
                        return (
                          <i
                            key={i}
                            style={{
                              height: `${Math.min(100, a * state.particles * 30 + 4)}%`,
                            }}
                          />
                        );
                      })}
                    </div>
                    <div className="tiny">
                      Particles reweighted after each negative scan.
                    </div>
                  </div>
                </aside>
              )}
            </div>
            {tab === "Parallel Worlds" && rival && (
              <div className="compare">
                <div>
                  <b>WORLD A</b> {pct(state.expected)} expected ·{" "}
                  {pct(state.score)} revealed
                </div>
                <div>
                  <b>WORLD B</b> {pct(rival.state.expected)} expected ·{" "}
                  {pct(rival.state.score)} revealed
                </div>
                <label>
                  World B strategy{" "}
                  <select
                    value={other}
                    onChange={(e) => setOther(e.target.value)}
                  >
                    {Object.entries(strategies).map(([k, v]) => (
                      <option key={k} value={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
                <button className="btn small" onClick={openParallel}>
                  Resynchronize
                </button>
              </div>
            )}
            <div className="timeline">
              <div className="timeline-top">
                <div>{control}</div>
                <div className="tiny">
                  SCAN {state.step} / 12 <span className="accent">●</span>{" "}
                  {state.truth ? "TRUTH REVEALED" : "SEARCH INFERENCE"}
                </div>
              </div>
              <div className="timeline-row">
                <div className="tick-row">
                  {Array.from({ length: 13 }, (_, i) => (
                    <button
                      className={
                        "tick " +
                        (i <= state.step ? "done " : "") +
                        (rewind === i ? "selected" : "")
                      }
                      key={i}
                      disabled={i > state.step}
                      onClick={() => {
                        setPlaying(false);
                        setRewind(i);
                      }}
                    >
                      <i />
                      <span>{i}h</span>
                    </button>
                  ))}
                </div>
                <button
                  className="btn small"
                  disabled={busy}
                  onClick={() => fork()}
                >
                  <GitBranch size={15} /> Fork at +{rewind}h
                </button>
              </div>
            </div>
          </main>
        )}
      {tab === "Research Lab" && (
        <main className="lab">
          <div className="eyebrow">
            <Activity size={14} /> REPRODUCIBLE EVALUATION
          </div>
          <h1>
            Research Lab<span className="accent">.</span>
          </h1>
          <p>
            Historical replay benchmarks for forecast quality and search policy
            effectiveness. Sensitivity runs vary particle count, travel budget,
            sensor scale, or planning horizon. Compare scores alongside mean
            vessel travel.
          </p>
          {!experiments ? (
            <div className="loading">
              {busy
                ? "Loading experiment results…"
                : "Experiment results unavailable."}
            </div>
          ) : (
            <>
              <div className="metrics">
                <Metric
                  title="EVALUATED SCENARIOS"
                  value={experiments.count.toLocaleString()}
                  sub="Historical replay"
                />
                <Metric
                  title="FORECAST MODELS"
                  value={String(experiments.models.length)}
                  sub="Out-of-sample evaluation"
                />
                <Metric
                  title="POLICY / SENSITIVITY RUNS"
                  value={String(experiments.strategies.length)}
                  sub="Historical truth replay"
                />
                <Metric
                  title="COHERENCE DELTA"
                  value={experiments.delta ? pp(experiments.delta.mean) : "—"}
                  sub={
                    experiments.delta
                      ? `${pp(experiments.delta.low)} to ${pp(experiments.delta.high)} interval`
                      : "Unavailable"
                  }
                />
              </div>
              {experiments.matchedDistance && (
                <section className="panel matched-distance">
                  <div className="eyebrow">EXPLORATORY / MATCHED ACTUAL DISTANCE</div>
                  <h3>Equal-distance search comparison</h3>
                  <p>Primary policies share a maximum travel budget. At exactly {experiments.matchedDistance.distance_km} km actual travel (n={experiments.matchedDistance.count}), coherent scored {pct(experiments.matchedDistance.coherent.mean)} and shuffled scored {pct(experiments.matchedDistance.shuffled.mean)}. Difference {pp(experiments.matchedDistance.difference.mean, 2)} (95% interval {pp(experiments.matchedDistance.difference.low, 2)} to {pp(experiments.matchedDistance.difference.high, 2)}). This matched-distance result shows no clear coherence advantage.</p>
                </section>
              )}
              <div className="lab-grid">
                <section className="panel">
                  <div className="eyebrow">01 / FORECAST VALIDATION</div>
                  <h2>Trajectory accuracy</h2>
                  <p>
                    Displacement and probabilistic scores, as reported by the
                    benchmark.
                  </p>
                  <table>
                    <thead>
                      <tr>
                        <th>MODEL</th>
                        <th>ADE (km)</th>
                        <th>FDE (km)</th>
                        <th>ENERGY (km)</th>
                        <th>90% COVERAGE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {experiments.models.map((m) => (
                        <tr key={m.name}>
                          <td>
                            {m.name === "raw"
                              ? "Physics uncalibrated"
                              : models[m.name] || m.name}
                          </td>
                          <td>{fmt(m.ade, 2)}</td>
                          <td>{fmt(m.fde, 2)}</td>
                          <td>{fmt(m.energy, 2)}</td>
                          <td>{pct(m.coverage)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
                <section className="panel">
                  <div className="eyebrow">02 / SEARCH VALIDATION</div>
                  <h2>Policy effectiveness</h2>
                  <p>Detection score with reported uncertainty intervals.</p>
                  {experiments.strategies.map((s) => (
                    <div className="result" key={s.name}>
                      <div>
                        <b>{policyLabel(s.name)}</b>
                        <strong>{pct(s.score)}</strong>
                      </div>
                      <div className="result-bar">
                        <span style={{ width: pct(s.score) }} />
                        <i
                          style={{
                            left: pct(s.low),
                            width: pct(s.high - s.low),
                          }}
                        />
                      </div>
                      <small>
                        {pct(s.low)} – {pct(s.high)}{" "}
                        {s.count ? ` / n=${s.count}` : null}
                        {s.km !== undefined
                          ? ` / ${fmt(s.km, 1)} km mean travel`
                          : null}
                      </small>
                    </div>
                  ))}
                </section>
              </div>
            </>
          )}
        </main>
      )}
      <footer>
        <span>
          <Waves size={13} /> ADRIFT / LAGRANGIAN SEARCH SYSTEM
        </span>
        <span>
          REAL OBSERVATIONS · PROBABILISTIC INFERENCE · HISTORICAL REPLAY
        </span>
        <span>V.01</span>
      </footer>
    </div>
  );
}
const pp = (n: number, precision = 1) => `${n >= 0 ? "+" : ""}${(n * 100).toFixed(precision)} pp`;
const policyLabel = (name: string) =>
  strategies[name] ||
  (
    {
      damped_coherent: "Damped / coherent",
      damped_shuffled: "Damped / shuffled",
      raw: "Physics uncalibrated",
      particles128: "128 particles",
      speed4: "4 km travel budget",
      radius4: "4 km sensor scale",
      horizon2: "2-scan planning horizon",
    } as Record<string, string>
  )[name] ||
  name;
function Metric({
  title,
  value,
  sub,
}: {
  title: string;
  value: string;
  sub: string;
}) {
  return (
    <div className="metric">
      <span>{title}</span>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Waves } from "lucide-react";
import "./live.css";

const REPO = "youssef061204/ADRIFT";
const LOG = `https://raw.githubusercontent.com/${REPO}/live-log/`;
const TREE = `https://github.com/${REPO}/blob/live-log/`;

type Score = { ade: number; coverage: number };
type Pool = {
  forecasts: number;
  hours: number;
  buoys: number;
  tcn: Score;
  velocity: Score;
  difference?: { mean: number; low: number; high: number };
};
type Day = {
  date: string;
  status: "scored" | "pending" | "due" | "missed";
  issued_at?: string;
  buoys?: number;
  sha256?: string;
  score?: Pool | null;
  rolling7?: Pool | null;
  unscored?: number;
};
type Summary = {
  updated_at: string;
  first: string;
  published: number;
  scored: number;
  missed: number;
  all_time: Pool | null;
  last30: Pool | null;
  ledger_entries: number;
  days: Day[];
};
type Buoy = {
  id: string;
  origin: string;
  lat: number;
  lon: number;
  history: [number, number][];
  tcn: [number, number][];
  tcn_sd: [number, number][];
  velocity: [number, number];
};
type Forecast = { date: string; issued_at: string; scored_after: string; buoys: Buoy[] };
type ScoredBuoy = {
  id: string;
  hours: number;
  truth?: [number, number, number][];
  tcn?: { ade: number };
  velocity?: { ade: number };
};

const km = (v: number) => `${v.toFixed(2)} km`;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const utc = (s: string) => s.slice(0, 16).replace("T", " ") + " UTC";
const load = async <T,>(name: string): Promise<T> => {
  const response = await fetch(LOG + name);
  if (!response.ok) throw new Error(`${name} could not be loaded (${response.status})`);
  return response.json();
};
const STATUS = {
  scored: "✓ Scored",
  pending: "◷ Waiting for outcome",
  due: "◷ Due today",
  missed: "✕ Missed",
};

function Chart({ days }: { days: Day[] }) {
  const points = days.filter((d) => d.rolling7);
  const [at, setAt] = useState<number>();
  if (!points.length)
    return (
      <p className="empty">
        No forecast has been scored yet. The first score appears about 60 hours after the first
        forecast, once the buoys have reported where they really went.
      </p>
    );
  const W = 900, H = 330, L = 46, R = 130, T = 24, B = 40;
  const top = Math.max(2, Math.ceil(Math.max(...points.flatMap((d) => [d.rolling7!.tcn.ade, d.rolling7!.velocity.ade])) / 2) * 2);
  const first = Date.parse(points[0].date), last = Date.parse(points[points.length - 1].date);
  const x = (d: Day) => (last === first ? (L + W - R) / 2 : L + ((Date.parse(d.date) - first) / (last - first)) * (W - L - R));
  const y = (v: number) => H - B - (v / top) * (H - T - B);
  const series = [
    { key: "tcn" as const, name: "ADRIFT" },
    { key: "velocity" as const, name: "Constant velocity" },
  ];
  const end = points[points.length - 1].rolling7!;
  const apart = Math.abs(y(end.tcn.ade) - y(end.velocity.ade)) >= 16;
  const chosen = at === undefined ? undefined : points[at];
  return (
    <div className="chart">
      <div className="legend">
        {series.map((s) => (
          <span key={s.key}><i className={s.key} />{s.name}</span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        tabIndex={0}
        aria-label={`Rolling 7-day average error. Latest: ADRIFT ${km(end.tcn.ade)}, constant velocity ${km(end.velocity.ade)}. Every value is in the table below.`}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const px = ((e.clientX - box.left) / box.width) * W;
          setAt(points.reduce((best, d, i) => (Math.abs(x(d) - px) < Math.abs(x(points[best]) - px) ? i : best), 0));
        }}
        onPointerLeave={() => setAt(undefined)}
        onBlur={() => setAt(undefined)}
        onKeyDown={(e) => {
          const step = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
          if (step) setAt(Math.max(0, Math.min(points.length - 1, (at ?? points.length - 1) + step)));
        }}
      >
        {[0, top / 2, top].map((v) => (
          <g key={v}>
            <line className="grid" x1={L} x2={W - R} y1={y(v)} y2={y(v)} />
            <text x={L - 8} y={y(v) + 4} textAnchor="end">{v}</text>
          </g>
        ))}
        <text x={x(points[0])} y={H - 8} textAnchor={points.length > 1 ? "start" : "middle"}>{points[0].date}</text>
        {points.length > 1 && <text x={W - R} y={H - 8} textAnchor="end">{points[points.length - 1].date}</text>}
        {chosen && <line className="cross" x1={x(chosen)} x2={x(chosen)} y1={T} y2={H - B} />}
        {series.map((s) => (
          <g key={s.key}>
            <polyline className={s.key} points={points.map((d) => `${x(d)},${y(d.rolling7![s.key].ade)}`).join(" ")} />
            {(chosen ? [chosen] : [points[points.length - 1]]).map((d) => (
              <circle key={d.date} className={s.key} cx={x(d)} cy={y(d.rolling7![s.key].ade)} r={5} />
            ))}
            {apart && <text className="name" x={x(points[points.length - 1]) + 10} y={y(end[s.key].ade) + 4}>{s.name}</text>}
          </g>
        ))}
      </svg>
      <p className="readout" aria-live="polite">
        {(() => {
          const d = chosen ?? points[points.length - 1];
          return <>7 days to {d.date}: <b>{km(d.rolling7!.tcn.ade)}</b> ADRIFT, <b>{km(d.rolling7!.velocity.ade)}</b> constant velocity</>;
        })()}
      </p>
    </div>
  );
}

function Track({ buoy, score }: { buoy: Buoy; score?: ScoredBuoy }) {
  const truth = (score?.truth ?? []).map(([, e, n]) => [e, n] as [number, number]);
  const straight = buoy.tcn.map((_, i) => [buoy.velocity[0] * (i + 1), buoy.velocity[1] * (i + 1)] as [number, number]);
  const r = 2.1460; // radius holding 90% of a two-dimensional normal
  const rings = [11, 23, 35].map((i) => ({ c: buoy.tcn[i], s: buoy.tcn_sd[i] }));
  const all = [
    ...buoy.history, ...buoy.tcn, ...straight, ...truth,
    ...rings.flatMap(({ c, s }) => [[c[0] - r * s[0], c[1] - r * s[1]], [c[0] + r * s[0], c[1] + r * s[1]]] as [number, number][]),
  ];
  const [x0, x1] = [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))];
  const [y0, y1] = [Math.min(...all.map((p) => p[1])), Math.max(...all.map((p) => p[1]))];
  const W = 640, H = 420, pad = 24;
  const k = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
  const at = ([e, n]: [number, number]) => [W / 2 + (e - (x0 + x1) / 2) * k, H / 2 - (n - (y0 + y1) / 2) * k];
  const line = (p: [number, number][]) => p.map((q) => at(q).map((v) => v.toFixed(1)).join(",")).join(" ");
  const bar = [1, 2, 5, 10, 20, 50, 100, 200].find((v) => v * k > 60) ?? 200;
  const [ox, oy] = at([0, 0]);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Track of buoy ${buoy.id}: 48 hours of history and the 36-hour forecast`}>
      {rings.map(({ c, s }, i) => {
        const [cx, cy] = at(c);
        return <ellipse key={i} className="ring" cx={cx} cy={cy} rx={r * s[0] * k} ry={r * s[1] * k} />;
      })}
      <polyline className="past" points={line(buoy.history)} />
      <polyline className="velocity" points={line([[0, 0], ...straight])} />
      <polyline className="tcn" points={line([[0, 0], ...buoy.tcn])} />
      {truth.length > 0 && <polyline className="truth" points={line(truth)} />}
      <circle className="origin" cx={ox} cy={oy} r={5} />
      <line className="scale" x1={pad} x2={pad + bar * k} y1={H - 12} y2={H - 12} />
      <text x={pad} y={H - 18}>{bar} km</text>
    </svg>
  );
}

function Detail({ day }: { day: Day }) {
  const [forecast, setForecast] = useState<Forecast>();
  const [scores, setScores] = useState<Record<string, ScoredBuoy>>({});
  const [id, setId] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    setForecast(undefined);
    setScores({});
    setError("");
    Promise.all([
      load<Forecast>(`forecasts/${day.date}.json`),
      day.status === "scored" ? load<{ buoys: ScoredBuoy[] }>(`scores/${day.date}.json`) : undefined,
    ]).then(
      ([f, s]) => {
        if (!live) return;
        setForecast(f);
        setScores(Object.fromEntries((s?.buoys ?? []).map((b) => [b.id, b])));
        setId((old) => (f.buoys.some((b) => b.id === old) ? old : f.buoys[0].id));
      },
      (e) => live && setError(String(e.message)),
    );
    return () => { live = false; };
  }, [day.date, day.status]);
  if (error) return <p role="alert">{error}</p>;
  const buoy = forecast?.buoys.find((b) => b.id === id);
  if (!forecast || !buoy) return <p>Loading {day.date}…</p>;
  const score = scores[id];
  return (
    <div className="detail">
      <Track buoy={buoy} score={score} />
      <div>
        <label>
          Buoy
          <select value={id} onChange={(e) => setId(e.target.value)}>
            {forecast.buoys.map((b) => <option key={b.id}>{b.id}</option>)}
          </select>
        </label>
        <ul className="keys">
          <li><i className="past" />Where it had been (48 hours)</li>
          <li><i className="tcn" />ADRIFT forecast (36 hours)</li>
          <li><i className="velocity" />Constant velocity</li>
          <li><i className="ring" />90% area at 12, 24 and 36 hours</li>
          <li><i className="truth" />Where it went {score?.truth ? "" : "(not known yet)"}</li>
        </ul>
        <dl>
          <dt>Last fix used</dt><dd>{utc(buoy.origin)}</dd>
          <dt>Position</dt><dd>{buoy.lat.toFixed(2)}, {buoy.lon.toFixed(2)}</dd>
          <dt>Published</dt><dd>{utc(forecast.issued_at)}</dd>
          <dt>Scored from</dt><dd>{utc(forecast.scored_after)}</dd>
          {score?.tcn && score.velocity && (
            <><dt>Average error</dt><dd>{km(score.tcn.ade)} against {km(score.velocity.ade)}</dd></>
          )}
        </dl>
        <a href={`${TREE}forecasts/${day.date}.json`}>Published file</a>
      </div>
    </div>
  );
}

function App() {
  const [data, setData] = useState<Summary>();
  const [error, setError] = useState("");
  const [open, setOpen] = useState<string>();
  const detail = useRef<HTMLElement>(null);
  useEffect(() => {
    load<Summary>("summary.json").then(setData, (e) => setError(String(e.message)));
  }, []);
  const days = [...(data?.days ?? [])].reverse();
  const day = days.find((d) => d.date === open && d.issued_at) ?? days.find((d) => d.issued_at);
  const all = data?.all_time;
  return (
    <>
      <header>
        <a className="brand" href="./"><Waves size={26} />ADRIFT</a>
        <nav><a href="./">Simulator</a><a href="./recover.html">Recover a buoy</a><a aria-current="page" href="./live.html">Live forecasts</a></nav>
      </header>
      <main>
        <h1>Forecasts published before the outcome</h1>
        <p className="lead">
          Every day ADRIFT predicts where real drifting buoys will go over the next 36 hours, publishes the
          forecast, then scores it when the buoys report in. Nothing is edited or deleted afterwards.
        </p>
        {error && <p role="alert">{error}</p>}
        {!data && !error && <p>Loading the forecast log…</p>}
        {data && (
          <>
            <dl className="stats">
              <div><dt>Forecast days</dt><dd>{data.published}</dd></div>
              <div><dt>Days missed</dt><dd>{data.missed}</dd></div>
              <div><dt>Average error, ADRIFT</dt><dd>{all ? km(all.tcn.ade) : "Not scored yet"}</dd></div>
              <div><dt>Average error, constant velocity</dt><dd>{all ? km(all.velocity.ade) : "Not scored yet"}</dd></div>
              <div><dt>Inside the 90% area</dt><dd>{all ? pct(all.tcn.coverage) : "Not scored yet"}</dd></div>
            </dl>
            {all?.difference && (
              <p>
                ADRIFT minus constant velocity: {km(all.difference.mean)}, 95% interval {all.difference.low.toFixed(2)} to{" "}
                {all.difference.high.toFixed(2)} km, over {all.forecasts} forecasts of {all.buoys} buoys. Below zero favours ADRIFT.
              </p>
            )}
            <section>
              <h2>Error over the last 7 scored days, km</h2>
              <Chart days={data.days} />
            </section>
            {day && (
              <section ref={detail}>
                <h2>Forecast of {day.date}</h2>
                <Detail day={day} />
              </section>
            )}
            <section>
              <h2>Every day since {data.first}</h2>
              <div className="scroll">
                <table>
                  <thead>
                    <tr><th>Day</th><th>Status</th><th>Buoys</th><th>ADRIFT</th><th>Constant velocity</th><th>In 90% area</th><th>SHA-256</th></tr>
                  </thead>
                  <tbody>
                    {days.map((d) => (
                      <tr key={d.date} className={d.status}>
                        <td>
                          {d.issued_at ? (
                            <button onClick={() => { setOpen(d.date); detail.current?.scrollIntoView({ block: "start" }); }}>{d.date}</button>
                          ) : d.date}
                        </td>
                        <td>{STATUS[d.status]}</td>
                        <td>{d.score ? `${d.score.forecasts} of ${d.buoys}` : d.buoys ?? ""}</td>
                        <td>{d.score ? km(d.score.tcn.ade) : ""}</td>
                        <td>{d.score ? km(d.score.velocity.ade) : ""}</td>
                        <td>{d.score ? pct(d.score.tcn.coverage) : ""}</td>
                        <td>{d.sha256 && <a href={`${TREE}forecasts/${d.date}.json`}><code>{d.sha256.slice(0, 12)}</code></a>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
            <section className="notes">
              <h2>How it is scored</h2>
              <ul>
                <li>Only hours that start at least one hour after publication count. Buoys report a few hours late, so the first few forecast hours are usually left out for both methods.</li>
                <li>Constant velocity means the buoy keeps its average velocity from the last six hours.</li>
                <li>A buoy is used when it has a fix from the last 8 hours, at least 44 of its last 48 hourly fixes, and is more than 100 km from land. That choice is made before the forecast.</li>
                <li>Buoys that stop reporting cannot be scored. The table shows how many were.</li>
                <li>The model was trained on 2017 to 2022 data and does not change from day to day.</li>
                <li>
                  Each file's hash is chained to the one before it in a <a href={`${TREE}ledger.jsonl`}>public ledger</a>, and the
                  ledger's hash is sent to <a href={`https://github.com/${REPO}/attestations`}>Sigstore's public log</a>, so a changed or back-dated forecast can be detected.
                </li>
                <li>Positions come from <a href="https://osmc.noaa.gov/erddap/tabledap/OSMC_30day.html">NOAA's OSMC feed</a>. This is research, not a search and rescue service.</li>
              </ul>
              <p>Log updated {utc(data.updated_at)}.</p>
            </section>
          </>
        )}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);

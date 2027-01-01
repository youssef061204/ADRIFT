import { useDeferredValue, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { Waves } from "lucide-react";
import "./live.css";
import "./recover.css";
import {
  area,
  centre,
  forecast,
  gpx,
  HORIZON,
  plan,
  readFixes,
  toLocal,
  toPlace,
  type Model,
  type Point,
  type Route,
} from "./recover";

const LOG = "https://raw.githubusercontent.com/youssef061204/ADRIFT/live-log/";
const NM = 1.852;
type Live = { id: string; origin: string; lat: number; lon: number; history: Point[] };

const utc = (seconds: number) => new Date(seconds * 1000).toISOString().slice(0, 16).replace("T", " ");
const place = ([lat, lon]: Point) => `${lat.toFixed(4)}, ${lon.toFixed(4)}`;

function describe(buoy: Live) {
  const last = Date.parse(buoy.origin) / 1000;
  return buoy.history
    .map((p, i) => {
      const [lat, lon] = toPlace([buoy.lat, buoy.lon], p);
      return `${utc(last + (i + 1 - buoy.history.length) * 3600)}, ${lat.toFixed(4)}, ${lon.toFixed(4)}`;
    })
    .join("\n");
}

function App() {
  const [model, setModel] = useState<{ model: Model; weights: Float32Array }>();
  const [live, setLive] = useState<Live[]>([]);
  const [trouble, setTrouble] = useState("");
  const [chosen, setChosen] = useState("");
  const [text, setText] = useState("");
  const [from, setFrom] = useState("");
  const [leaves, setLeaves] = useState("");
  const [knots, setKnots] = useState("8");
  const [hours, setHours] = useState("8");
  const [sight, setSight] = useState("0.5");

  /** Puts the boat 15 nautical miles south of the last position, leaving four hours after it. */
  function fill(value: string) {
    setText(value);
    try {
      const fixes = readFixes(value);
      const last = fixes[fixes.length - 1];
      setFrom(place(toPlace([last.lat, last.lon], [0, -15 * NM])));
      setLeaves(utc(last.time + 4 * 3600).replace(" ", "T"));
    } catch {
      // The message under the box already says what is wrong.
    }
  }
  function choose(buoy: Live) {
    setChosen(buoy.id);
    fill(describe(buoy));
  }
  useEffect(() => {
    Promise.all([
      fetch("recover/model.json").then((r) => r.json()),
      fetch("recover/model.bin").then((r) => r.arrayBuffer()),
    ]).then(
      ([m, w]) => setModel({ model: m, weights: new Float32Array(w) }),
      () => setTrouble("The forecaster didn't load. Check your connection and reload the page."),
    );
    (async () => {
      const summary = await (await fetch(`${LOG}summary.json`)).json();
      const day = summary.days.filter((d: { issued_at?: string }) => d.issued_at).pop();
      const buoys: Live[] = (await (await fetch(`${LOG}forecasts/${day.date}.json`)).json()).buoys;
      setLive(buoys);
      choose(buoys[0]);
    })().catch(() => setTrouble("Today's buoys didn't load. You can still paste positions."));
  }, []);

  const input = useDeferredValue(JSON.stringify({ text, from, leaves, knots, hours, sight }));
  const result = useMemo(() => {
    const v = JSON.parse(input) as Record<string, string>;
    if (!model || !v.text.trim()) return null;
    try {
      const fixes = readFixes(v.text);
      const last = fixes[fixes.length - 1];
      const origin: Point = [last.lat, last.lon];
      const start = v.from.split(/[,\s]+/).filter(Boolean).map(Number);
      if (start.length !== 2 || start.some((n) => !Number.isFinite(n)) || Math.abs(start[0]) > 90 || Math.abs(start[1]) > 360)
        throw new Error("Write the boat's position as latitude, longitude in decimal degrees.");
      const wait = (Date.parse(`${v.leaves}Z`) / 1000 - last.time) / 3600;
      if (!Number.isFinite(wait)) throw new Error("Choose when the boat leaves.");
      if (wait < 0) throw new Error("The boat leaves before the buoy's last position. Check the times, which are in UTC.");
      const amount = (value: string, name: string, most: number) => {
        const n = Number(value);
        if (!(n > 0 && n <= most)) throw new Error(`${name} should be more than 0 and at most ${most}.`);
        return n;
      };
      const boat = {
        from: toLocal(origin, start as Point),
        leaves: wait,
        speed: amount(v.knots, "Search speed", 40) * NM,
        hours: amount(v.hours, "Search time", 24),
        sight: amount(v.sight, "Sighting distance", 5) * NM,
      };
      const f = forecast(model.model, model.weights, fixes);
      return { fixes, origin, last, f, boat, route: plan(f, boat) };
    } catch (error) {
      return { error: error instanceof Error ? error.message : "That didn't work." };
    }
  }, [input, model]);

  function save(route: Route, origin: Point, time: number) {
    const url = URL.createObjectURL(
      new Blob([gpx(route, origin, time, `Search ${chosen || "buoy"}`.trim())], { type: "application/gpx+xml" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "search-route.gpx";
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <>
      <header>
        <a className="brand" href="./"><Waves size={26} />ADRIFT</a>
        <nav>
          <a href="./">Simulator</a>
          <a aria-current="page" href="./recover.html">Recover a buoy</a>
          <a href="./live.html">Live forecasts</a>
        </nav>
      </header>
      <main>
        <h1>Find a drifting buoy</h1>
        <p className="lead">
          Paste the buoy’s last positions and say where your boat is. ADRIFT forecasts the drift and
          plans the search route most likely to bring the buoy into sight.
        </p>
        {trouble && <p role="alert">{trouble}</p>}
        <form className="ask" onSubmit={(e) => e.preventDefault()}>
          <div>
            {live.length > 0 && (
              <label>
                A real buoy drifting now
                <select value={chosen} onChange={(e) => { const b = live.find((x) => x.id === e.target.value); if (b) choose(b); }}>
                  {!chosen && <option value="">Your own positions</option>}
                  {live.map((b) => <option key={b.id}>{b.id}</option>)}
                </select>
              </label>
            )}
            <label>
              Time (UTC), latitude, longitude
              <textarea rows={9} spellCheck={false} value={text} placeholder="2026-06-01 14:00, 43.1000, -60.2000"
                onChange={(e) => { setText(e.target.value); setChosen(""); }}
                onPaste={(e) => { const box = e.currentTarget; if (box.selectionStart === 0 && box.selectionEnd === box.value.length) { e.preventDefault(); setChosen(""); fill(e.clipboardData.getData("text")); } }} />
            </label>
          </div>
          <div className="boat">
            <label className="full">Boat’s position<input value={from} onChange={(e) => setFrom(e.target.value)} /></label>
            <label className="full">Leaves (UTC)<input type="datetime-local" value={leaves} onChange={(e) => setLeaves(e.target.value)} /></label>
            <label>Speed, knots<input inputMode="decimal" value={knots} onChange={(e) => setKnots(e.target.value)} /></label>
            <label>Hours to search<input inputMode="decimal" value={hours} onChange={(e) => setHours(e.target.value)} /></label>
            <label className="full">How close you need to be to spot it, nautical miles<input inputMode="decimal" value={sight} onChange={(e) => setSight(e.target.value)} /></label>
          </div>
        </form>
        {result && "error" in result && <p role="alert" className="wrong">{result.error}</p>}
        {result && !("error" in result) && (
          <>
            <dl className="stats">
              <div><dt>Chance of coming within sight</dt><dd>{(result.route.chance * 100).toFixed(0)}%</dd></div>
              <div><dt>Search starts (UTC)</dt><dd>{utc(result.last.time + result.route.arrives * 3600)}</dd></div>
              <div><dt>Go first to</dt><dd>{place(toPlace(result.origin, result.route.stops[0].at))}</dd></div>
            </dl>
            {result.f.method === "steady" && (
              <p className="wrong">
                There isn’t an hourly track for the last 48 hours, so this assumes the buoy keeps its recent
                speed. That is less accurate. Add more positions if you have them.
              </p>
            )}
            <section>
              <Map {...result} />
            </section>
            <section>
              <div className="row">
                <h2>Route</h2>
                <button type="button" onClick={() => save(result.route, result.origin, result.last.time)}>Save for a chartplotter (GPX)</button>
              </div>
              <div className="scroll">
                <table>
                  <thead><tr><th>Stop</th><th>Time (UTC)</th><th>Latitude, longitude</th></tr></thead>
                  <tbody>
                    {result.route.stops.map((s, i) => (
                      <tr key={i}><td>{i + 1}</td><td>{utc(result.last.time + s.hour * 3600)}</td><td>{place(toPlace(result.origin, s.at))}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
        <section className="notes">
          <h2>How well it works</h2>
          <p>
            A simulated boat searched for 867 real buoys from January to March 2026, using only the 48
            hours before each last position. It searched for 8 hours at 8 knots. This is how often it came within 1 km:
          </p>
          <div className="scroll">
            <table>
              <thead><tr><th>Search starts after</th><th>ADRIFT</th><th>Following its recent speed</th><th>Circling its last position</th></tr></thead>
              <tbody>
                <tr><td>6 hours</td><td>87.9%</td><td>68.7%</td><td>53.3%</td></tr>
                <tr><td>12 hours</td><td>67.1%</td><td>44.1%</td><td>33.9%</td></tr>
                <tr><td>24 hours</td><td>41.9%</td><td>22.4%</td><td>17.4%</td></tr>
              </tbody>
            </table>
          </div>
          <ul>
            <li>It was trained on research buoys more than 100 km from land. Near a coast, or for anything that catches the wind, expect worse.</li>
            <li>It knows nothing about today’s wind, waves, traffic or hazards. Check the route on a chart before you sail it.</li>
            <li>The chance assumes the crew always sees the buoy inside the distance you gave.</li>
            <li>Forecasts end {HORIZON} hours after the last position.</li>
            <li>This is not for finding people. Call the coast guard.</li>
          </ul>
          <p>
            Positions you paste stay in your browser. Live positions come from{" "}
            <a href="https://osmc.noaa.gov/erddap/tabledap/OSMC_30day.html">NOAA’s OSMC feed</a>.{" "}
            <a href="https://github.com/youssef061204/ADRIFT/blob/main/docs/RECOVERY.md">Method and full results</a>
          </p>
        </section>
      </main>
    </>
  );
}

function Map({ fixes, origin, f, boat, route }: {
  fixes: { time: number; lat: number; lon: number }[];
  origin: Point;
  f: ReturnType<typeof forecast>;
  boat: { from: Point; hours: number };
  route: Route;
}) {
  const end = route.stops[route.stops.length - 1].hour;
  const past = fixes.map((x) => toLocal(origin, [x.lat, x.lon])).filter((p) => Math.hypot(...p) < 150);
  const drift = Array.from({ length: Math.floor(end) + 1 }, (_, h) => centre(f, h));
  const middle = (route.arrives + end) / 2;
  const ring = area(f, middle);
  const at = centre(f, middle);
  const stops = route.stops.map((s) => s.at);
  const all = [...stops, ...drift, boat.from, [0, 0] as Point, [at[0] - ring.long, at[1] - ring.long] as Point, [at[0] + ring.long, at[1] + ring.long] as Point];
  const [W, H, PAD] = [900, 560, 46];
  const range = (k: 0 | 1) => [Math.min(...all.map((p) => p[k])), Math.max(...all.map((p) => p[k]))];
  const [[x0, x1], [y0, y1]] = [range(0), range(1)];
  const scale = Math.min((W - 2 * PAD) / (x1 - x0 || 1), (H - 2 * PAD) / (y1 - y0 || 1));
  const x = (v: number) => W / 2 + (v - (x0 + x1) / 2) * scale;
  const y = (v: number) => H / 2 - (v - (y0 + y1) / 2) * scale;
  const line = (points: Point[]) => points.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ");
  const bar = [1, 2, 5, 10, 20, 50, 100].find((n) => n * NM * scale > 90) ?? 200;
  return (
    <div className="chart map">
      <ul className="keys across">
        <li><i className="past" />Where it has been</li>
        <li><i className="tcn" />Expected drift</li>
        <li><i className="ring" />Holds it 9 times in 10, halfway through the search</li>
        <li><i className="boat" />Boat</li>
      </ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Map of the buoy's track, its expected drift and the search route. Every stop is in the table below.">
        <clipPath id="frame"><rect width={W} height={H} /></clipPath>
        <g clipPath="url(#frame)">
          <ellipse className="ring" rx={ring.long * scale} ry={ring.short * scale}
            transform={`translate(${x(at[0])} ${y(at[1])}) rotate(${(-ring.angle * 180) / Math.PI})`} />
          <polyline className="past" points={line(past)} />
          <polyline className="boat-out" points={line([boat.from, stops[0]])} />
          <polyline className="boat" points={line(stops)} />
          <polyline className="tcn" points={line(drift)} />
          <circle className="origin" cx={x(0)} cy={y(0)} r={6} />
          <circle className="boat" cx={x(boat.from[0])} cy={y(boat.from[1])} r={6} />
          <text x={x(0) - 11} y={y(0) - 9} textAnchor="end">Last position</text>
          <text x={x(boat.from[0]) + 11} y={y(boat.from[1]) + 5}>Boat</text>
        </g>
        <line className="scale" x1={24} x2={24 + bar * NM * scale} y1={H - 20} y2={H - 20} />
        <text x={24} y={H - 30}>{bar} nautical {bar === 1 ? "mile" : "miles"}</text>
        <text x={W - 24} y={28} textAnchor="end">North is up</text>
      </svg>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);

import { useState } from "react";
export function Frontier({ controls }: { controls: any }) {
  const [horizon, setHorizon] = useState(3),
    [wait, setWait] = useState(true),
    [half, setHalf] = useState(true),
    [hover, setHover] = useState("");
  if (!controls) return null;
  const series = ["coherent", "independent"].map((name) => ({
    name,
    color: name === "coherent" ? "#76ddd5" : "#ffba69",
    points: [48, 72, 96].map((b) => {
      const row =
        controls.results[
          `factor_${b}_wait${+wait}_half${+half}_h${horizon}_${name}`
        ];
      return {
        budget: b,
        x: row.expected_km,
        y: row.score.mean,
        low: row.score.low,
        high: row.score.high,
      };
    }),
  }));
  const x = (v: number) => 60 + v * 5.6,
    y = (v: number) => 250 - 220 * v;
  return (
    <section className="legacy2">
      <h2>Search effectiveness versus expected travel</h2>
      <p>
        {controls.count} development trajectories, 256 particles. Adjust the
        feasible actions to inspect the exploratory resource trade-off.
      </p>
      <div className="controls2">
        <label>
          Planning horizon{" "}
          <select value={horizon} onChange={(e) => setHorizon(+e.target.value)}>
            {[1, 3, 6].map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <label>
          <input
            type="checkbox"
            checked={wait}
            onChange={(e) => setWait(e.target.checked)}
          />{" "}
          Allow stationary scans
        </label>
        <label>
          <input
            type="checkbox"
            checked={half}
            onChange={(e) => setHalf(e.target.checked)}
          />{" "}
          Allow half-speed moves
        </label>
      </div>
      <svg
        role="img"
        aria-label="Detection probability versus expected travel"
        viewBox="0 0 660 295"
        style={{ width: "100%", maxHeight: 350 }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1="60" y1={y(v)} x2="620" y2={y(v)} stroke="#34505a" />
            <text
              x="52"
              y={y(v) + 4}
              fill="#9fbac4"
              fontSize="11"
              textAnchor="end"
            >
              {100 * v}%
            </text>
          </g>
        ))}
        {[0, 24, 48, 72, 96].map((v) => (
          <text
            key={v}
            x={x(v)}
            y="270"
            fill="#9fbac4"
            fontSize="11"
            textAnchor="middle"
          >
            {v} km
          </text>
        ))}
        {series.map((s) => (
          <g key={s.name}>
            <polyline
              points={s.points.map((p) => `${x(p.x)},${y(p.y)}`).join(" ")}
              stroke={s.color}
              strokeWidth="2"
              fill="none"
            />
            {s.points.map((p) => (
              <g key={p.budget}>
                <line
                  x1={x(p.x)}
                  x2={x(p.x)}
                  y1={y(p.low)}
                  y2={y(p.high)}
                  stroke={s.color}
                  opacity=".55"
                />
                <circle
                  tabIndex={0}
                  onFocus={() =>
                    setHover(
                      `${s.name} · cap ${p.budget} km · ${(100 * p.y).toFixed(1)}% · expected ${p.x.toFixed(1)} km`,
                    )
                  }
                  onMouseEnter={() =>
                    setHover(
                      `${s.name} · cap ${p.budget} km · ${(100 * p.y).toFixed(1)}% · expected ${p.x.toFixed(1)} km`,
                    )
                  }
                  cx={x(p.x)}
                  cy={y(p.y)}
                  r="5"
                  fill={s.color}
                />
              </g>
            ))}
          </g>
        ))}
      </svg>
      <div className="canvaslegend-inline">
        <span style={{ color: "#76ddd5" }}>● Coherent</span> ·{" "}
        <span style={{ color: "#ffba69" }}>● Independent</span> ·{" "}
        {hover || "Select a point for the exact result."}
      </div>
    </section>
  );
}

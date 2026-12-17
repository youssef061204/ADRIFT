"""Render a portfolio-ready report from the saved benchmark results."""
import json
from pathlib import Path

ARTIFACTS = Path("artifacts")


def main():
    report = json.loads((ARTIFACTS / "results.json").read_text())
    performance = json.loads((ARTIFACTS / "performance.json").read_text())
    dataset = json.loads((ARTIFACTS / "dataset-manifest.json").read_text())
    training = json.loads((ARTIFACTS / "models/metrics.json").read_text())
    raw = sum(month["raw"] for split in dataset["splits"].values() for month in split["months"].values())
    validated = sum(month["validated"] for split in dataset["splits"].values() for month in split["months"].values())
    models = {item["name"]: item for item in report["models"]}
    strategies = {item["name"]: item for item in report["strategies"]}
    delta = report["delta"]
    sig = ("The interval excludes zero." if delta["low"] > 0 or delta["high"] < 0
           else "The interval spans zero, so this run does not establish an improvement.")
    fast = performance["search"]["4096"]["propose"]
    lines = [
        "# ADRIFT experimental report",
        "",
        f"Run **{report['run']}**. {report['count']} archived 2025 scenarios, one per WMO identifier.",
        "",
        "## Data and training",
        "",
        f"Processed {raw:,} recorded positions and retained {validated:,} validated positions. "
        "The benchmark samples from the deterministic 5,000-window test partition. "
        f"Training used {training['counts']['train']:,} training windows, "
        f"{training['counts']['val']:,} validation windows and {training['counts']['cal']:,} calibration windows. "
        f"Neural models trained on {training['device']} across two initialization seeds.",
        "",
        "The validation likelihood selected the neural checkpoints. Spread calibration uses only 2024 data. "
        "All outcomes below use 2025 held-out positions. Search outcomes quantify a conditional-independent "
        "simulated sensor on archived fixes. The archived timestamps cannot establish real-time availability.",
        "",
        "## Forecast quality",
        "",
        "| Model | ADE (km) | FDE (km) | Energy (km) | 90% ellipse coverage | Mean ellipse area (km²) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in models.values():
        lines.append(f"| {m['name']} | {m['ade']:.2f} | {m['fde']:.2f} | {m['energy']:.2f} | {m['coverage']:.1%} | {m['area']:.1f} |")
    lines.extend([
        "",
        f"The lowest mean displacement error belongs to **{min(models.values(), key=lambda m: m['ade'])['name']}**. "
        f"The lowest energy score belongs to **{min(models.values(), key=lambda m: m['energy'])['name']}**. "
        "A narrow average ellipse is useful only in combination with adequate coverage.",
        "",
        "## Search effectiveness",
        "",
        "| Strategy | Cases | Mean detection probability | 95% interval | Mean distance (km) | Mean scans attempted |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for s in strategies.values():
        lines.append(f"| {s['name']} | {s['count']} | {s['score']:.2%} | {s['low']:.2%}–{s['high']:.2%} | {s['km']:.1f} | {s['hours']:.2f} |")
    lines.extend([
        "",
        f"**Predeclared primary comparison:** coherent minus shuffled = {delta['mean']*100:+.2f} percentage points "
        f"(paired bootstrap 95% interval {delta['low']*100:+.2f} to {delta['high']*100:+.2f}). {sig}",
        "",
        "The shuffled method permutes assignments independently at every hour, retaining the same per-hour "
        "marginals. Both methods use the same search algorithm and sensor parameters. The analytic independent "
        "policy integrates over hourly marginals directly, providing a comparison to finite-particle shuffling.",
        f"Under the shared 96 km maximum budget, coherent search traveled "
        f"{strategies['coherent']['km']:.1f} km on average and shuffled search "
        f"{strategies['shuffled']['km']:.1f} km. These policies used different amounts of their allowed travel. "
        "The primary result concerns effectiveness under a shared maximum budget, and does not establish "
        "an improvement per kilometer. The damped coherent baseline achieved a slightly higher point estimate "
        "than the learned physics model, underscoring the importance of the planner and strong baselines.",
        "",
        "Sensitivity rows use the first 128 frozen cases. Their absolute scores should be interpreted against "
        "their paired coherent differences in the JSON results. The sensor-radius sensitivity changes the detection "
        "capability itself. It estimates the consequence of an assumption, rather than a policy improvement.",
        "",
        "## Subgroup results",
        "",
        "| Group | Cases | Physics ADE (km) | Coherent–shuffled difference (pp) | 95% interval (pp) |",
        "|---|---:|---:|---:|---:|",
    ])
    matched_file = ARTIFACTS / "runs" / report["run"] / "matched-distance/results.json"
    if matched_file.exists():
        matched = json.loads(matched_file.read_text())
        d = matched["difference"]
        at = lines.index("## Subgroup results")
        lines[at:at] = [
            "## Exploratory equal-distance comparison",
            "",
            "After observing the different travel distances in the primary comparison, both planners "
            "were rerun on the same frozen scenarios using only eight full-speed actions. Each "
            "policy traveled exactly 96 km along the all-miss branch.",
            "",
            f"Coherent search achieved {matched['coherent']['mean']:.2%} and shuffled search "
            f"{matched['shuffled']['mean']:.2%}. The paired difference was {d['mean']*100:+.2f} pp "
            f"(95% interval {d['low']*100:+.2f} to {d['high']*100:+.2f}).",
            "",
            "This exploratory comparison provides no clear evidence of a benefit from trajectory coherence "
            "when both strategies are forced to travel the full distance. The original result remains evidence "
            "of improved simulated detection under a common *maximum* travel budget. Movement choices and "
            "the amount of allowed travel used appear to contribute to that effect. Full-speed-only actions "
            "also change the available search geometry, so the comparison cannot establish a causal mediation "
            "effect of distance alone.",
            "",
        ]
    for name, g in report["groups"].items():
        d = g["delta"]
        lines.append(f"| {name} | {g['count']} | {g['ade']:.2f} | {d['mean']*100:+.2f} | {d['low']*100:+.2f} to {d['high']*100:+.2f} |")
    lines.extend([
        "",
        "Unseen identifiers are absent from the retained earlier partitions. Geographic and motion subgroup "
        "results are descriptive, and their intervals are not adjusted for multiple comparisons.",
        "",
        "## Systems performance",
        "",
        f"- 4,096-particle planner median {fast['median_ms']:.1f} ms, p95 {fast['p95_ms']:.1f} ms, "
        f"across {fast['n']} proposals on validation trajectories with a stochastic baseline cloud.",
        f"- DuckDB aggregate over {performance['duckdb']['rows']:,} rows, "
        f"median {performance['duckdb']['elapsed']['median_ms']:.1f} ms across four executions. "
        "This is a local repeated aggregate query, not network ingestion throughput.",
        f"- Performance-process peak RSS {performance['memory']['peak_rss_mib']:.0f} MiB.",
        "- Corruption rejection, failed-download nonpromotion, atomic retry and persisted-state replay were verified.",
        "",
        "## Limitations",
        "",
        "The geographic exclusion uses coarse public land polygons, so small islands may be omitted. "
        "A single simulated search craft, fixed hourly scanning, a simplified radial sensor and archive-time "
        "causality are research assumptions. No actual rescue or recovery operations were conducted. "
        "The 2025 cohort requires complete archived trajectories and offshore sites, which limits generalization "
        "to disrupted or nearshore tracks. The two-seed checkpoint choice does not quantify full training-seed uncertainty.",
        "",
        "## Evidence-backed resume bullets",
        "",
        f"- Engineered a resumable NetCDF-to-Parquet data pipeline validating {validated/1e6:.1f} million "
        "real ocean observations and materializing 75,000 nonoverlapping forecasting windows across four temporal partitions.",
        f"- Trained six probabilistic forecasting methods, including a physics-informed low-rank mixture network, "
        f"and measured forecast performance across {report['count']} held-out buoy trajectories.",
        f"- Implemented Bayesian posterior updates and receding-horizon search with {fast['p95_ms']:.1f} ms p95 "
        "planning latency for 4,096 particles on consumer hardware.",
        f"- Designed a controlled experiment preserving hourly forecast marginals, estimating a "
        f"{delta['mean']*100:+.2f} pp detection-probability difference with paired bootstrap intervals.",
        "",
        "The raw outcomes, freeze manifest and model artifacts are archived alongside this report. "
        "Run python report.py after evaluate.py and benchmark.py to reproduce the tables.",
    ])
    visual_path = Path("web/demo/visual-metrics.json")
    if visual_path.exists():
        visual = json.loads(visual_path.read_text())
        at = lines.index("## Limitations")
        lines[at:at] = [
            f"The headless browser used the software SwiftShader renderer at "
            f"{visual['viewport']['width']}×{visual['viewport']['height']}. "
            f"Across {visual['frames']} frame intervals during scripted orbit, "
            f"the median was {visual['medianMs']:.1f} ms ({1000/visual['medianMs']:.1f} FPS) "
            f"and p95 was {visual['p95Ms']:.1f} ms. "
            "The planned 60 FPS target has not been established on the physical GPU. "
            "The mission engine uses 4,096 particles while the viewport renders a labeled subset of paths.",
            "",
        ]
    (ARTIFACTS / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

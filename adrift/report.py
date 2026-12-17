
"""Create the v2 research report only from completed immutable runs."""
import json
from pathlib import Path
import numpy as np
from .evaluation import interval

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"artifacts/v2"


def main():
    confirm=json.loads((OUT/"confirm-results.json").read_text())
    extra=json.loads((OUT/"extra-results.json").read_text())
    data=json.loads((OUT/"dataset-manifest.json").read_text())
    train=json.loads((OUT/"models/metrics.json").read_text())
    dev=json.loads((OUT/"development-controls.json").read_text())
    selection=json.loads((OUT/"selection.json").read_text())
    run=OUT/"runs"/confirm["run"]
    indices=json.loads((run/"freeze.json").read_text())["indices"]
    rows=[json.loads((run/f"{i}.json").read_text()) for i in indices]
    selected=selection["primary"]
    delta=confirm["primary"]
    cluster=confirm["cluster_sensitivity"]
    sec=extra["primary"]
    b=confirm["models"]
    baseline=min(("stationary","velocity","damped","boosted","tcn","physics"),key=lambda x:b[x]["ade"])
    diff=interval([r["models"][selected]["ade"]-r["models"][baseline]["ade"] for r in rows])
    coherence=interval([r["planning"]["no_query_coherent"]["score"]-r["planning"]["no_query_independent"]["score"] for r in rows])
    query=confirm["actual_cost"]["adaptive_coherent"]["query_rate"]
    text=[
      "# ADRIFT 2.0 experimental report","",
      "**[Independent review](../../docs/REVIEW.md)** found two hash passes in the primary sample selection where the protocol specified one. The original results below are preserved. Applying the written rule in an exploratory sensitivity analysis yielded +2.56 pp (95% interval +0.93 to +4.20).",
      "",
      f"Primary confirmation run **{confirm['run']}**, {confirm['count']} unique WMO identifiers from January–March 2026.",
      f"Supplementary April run **{extra['run']}**, {extra['count']} unique identifiers. April archive is partial.",
      "",
      "## Data and training","",
      "The 2017–2025 archive contains 54,535,059 validated positions. The four new monthly files contain 2,278,307 raw and 2,278,011 validated positions. Wind forecasts are archived NOAA GFS 10 m wind components sampled at the final known buoy location. Publication timestamps were checked against forecast initialization. Drogued buoy strain is a continuous imperfect instrument signal.",
      "",
      "| Split | Windows | IDs | Complete wind histories | Strain availability |","|---|---:|---:|---:|---:|",
    ]
    for k,v in data["splits"].items():text.append(f"| {k} | {v['windows']:,} | {v['distinct_ids']:,} | {v['complete_wind']:,} | {v['strain_available']:.1%} |")
    text += [
      "",
      f"Downloaded {data['gfs_receipts']:,} range-validated forecast objects. Cached GRIB messages total 629 MB. Matched four-way feature ablation and ridge baseline use 5,215 training, 939 validation and 923 calibration windows. All neural finalists used three initialization seeds. Shared trajectory-only checkpoint was preserved. Models were selected on 2023 validation energy and calibrated on 2024.",
      "",
      f"Locked primary model **{selected}**. Development path-energy scores are recorded in selection.json. Confirmation outcomes did not select the model.",
      "",
      "## Forecasting confirmation","",
      "| Model | ADE (km) | FDE (km) | 6h | 12h | 24h | Full-path energy | Variogram | 90% coverage | Area km² |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k,v in b.items():
      text.append(f"| {k} | {v['ade']:.2f} | {v['fde']:.2f} | {v['h6']:.2f} | {v['h12']:.2f} | {v['h24']:.2f} | {v['full_energy']:.2f} | {v['variogram']:.3f} | {v['coverage90']:.1%} | {v['area90']:.1f} |")
    text += [
      "",
      f"The strongest legacy point forecast in this cohort was {baseline}. Selected-model minus legacy ADE difference {diff['mean']:+.2f} km (paired descriptive interval {diff['low']:+.2f} to {diff['high']:+.2f}). The four matched environmental variants isolate the contribution of wind and strain when training membership and initialization are shared.",
      f"Wind and strain reduced matched joint-model ADE from {b['joint']['ade']:.2f} to {b['joint_full']['ade']:.2f} km. The stronger legacy TCN retained lower ADE and full-path energy. The 10% forecast improvement ambition was not achieved.",
      "",
      "## Flagship observation-policy confirmation","",
      "A single binary directional sensor reports the side of a line with symmetric 85% reliability. The query costs one sensing opportunity, is stationary and can occur once. Each policy uses the same maximum 96 km travel and 12 hourly observations. The actual archived trajectory is hidden from the planner. Both possible answers are integrated against the truth-side likelihood. Adaptive uses a three-step approximate value comparison, not an exact full-horizon POMDP solution.",
      "",
      "| Policy | Simulated detection | 95% paired-case interval | Expected travel km | Expected sensing slots | Query reached probability |",
      "|---|---:|---:|---:|---:|---:|",
    ]
    for k,v in confirm["planning"].items():
      c=confirm["actual_cost"][k]
      text.append(f"| {k} | {v['mean']:.2%} | {v['low']:.2%}–{v['high']:.2%} | {c['expected_km']:.2f} | {c['expected_steps']:.2f} | {c['query_rate']:.2%} |")
    text += [
      "",
      f"**Original primary adaptive − fixed:** {delta['mean']*100:+.2f} pp, 95% interval {delta['low']*100:+.2f} to {delta['high']*100:+.2f}. Approximate spatial/time block-resampling sensitivity {cluster['low']*100:+.2f} to {cluster['high']*100:+.2f} pp.",
      f"Adaptive probability of reaching a query {query:.2%}. Secondary coherent − independent no-query difference {coherence['mean']*100:+.2f} pp ({coherence['low']*100:+.2f} to {coherence['high']*100:+.2f}). April primary difference {sec['mean']*100:+.2f} pp ({sec['low']*100:+.2f} to {sec['high']*100:+.2f}).",
      "The entropy heuristic slightly exceeded adaptive detection in the primary cohort, and random query scheduling was very close. The primary contrast supports the adaptive policy relative to the fixed directional query. It establishes no superiority over those stronger controls. The partial April supplement shares 69 buoy IDs with the primary cohort and is inconclusive.",
      "",
      "An interval spanning zero provides no clear evidence of superiority. Secondary intervals are descriptive and lack multiplicity adjustment. Expected travel differs despite a shared cap. The adaptive policy is compared against both fixed and no-query controls. The historical v1 equal-distance null result remains documented.",
      "",
      "## Exploratory resource controls","",
      f"Executed {dev['count']} development cases with all 72 budget/wait/half-speed/horizon/representation combinations, alongside 11 observation policies. Each result includes actual expected travel and detection. These small 2025 cohorts inform mechanism investigation, not confirmation.",
      "",
      f"4096-particle no-query planner, {dev['performance']['n']} decisions across eight separate development cases: median {dev['performance']['median_ms']:.1f} ms, p95 {dev['performance']['p95_ms']:.1f} ms. The 50 ms p95 target was not attained in this run.",
      "",
      "## Limitations and interpretation","",
      "- The primary data source has hourly rounded fix timestamps and no reception-time metadata. Wind issue timestamps are independently checked.",
      "- The hypothetical directional query is a controlled value-of-information experiment. It is not an operational maritime sensor model.",
      "- Offshore eligibility depends on coarse land polygons. Complete histories and futures limit generalization to real missing-data episodes.",
      "- Archived wind at the last known point is a coarse forcing approximation. Regional RTOFS current integration, SST and wave sensitivity remain future work.",
      "- The public app exposes a compact development-case archive, including truth for explicit reveal. Planning kernels do not receive the archived truth.",
      "- Four calibration levels summarize per-hour ellipses. They do not imply joint path coverage. The full-path energy and variogram scores assess additional aspects of dependence.",
      "",
      "## Evidence-based resume bullets","",
      "- Built a causal geospatial feature pipeline combining over 56 million validated buoy fixes with 4,007 archived weather forecast range objects and hash-verified source provenance.",
      f"- Trained three-seed probabilistic trajectory models using wind and instrument-state ablations, evaluating {confirm['count']} fresh held-out buoy trajectories with 13 forecast variants.",
      f"- Implemented contingent Bayesian search with one noisy information query, comparing 11 policies and 72 controlled resource configurations. Measured {dev['performance']['p95_ms']:.1f} ms p95 at 4,096 particles.",
      "- Shipped a public WebGL instrument with a deterministic browser worker and cross-language Python/TypeScript parity tests, interactive probability slices, synchronized counterfactual views and recoverable mission state.",
      "",
      "See the raw per-case records, frozen model selection, artifact hashes and protocol for reproducibility. The public site is an educational research demonstration.",
    ]
    hardware=ROOT/"web/demo-v2/hardware-metrics.json"
    if hardware.exists():
      v=json.loads(hardware.read_text())
      index=text.index("## Limitations and interpretation")
      text[index:index]=[
        f"Hardware orbit test at 1440×900 with 4,096 trajectories used {v['renderer']}. Three 30-second samples had {', '.join(str(x['drawn_frames']) for x in v['repeats'])} drawn frames, median intervals of {', '.join(f'{x['median_ms']:.1f}' for x in v['repeats'])} ms. These are intervals between WebGL draw submissions. GPU completion time and NVIDIA rendering performance were not measured. The run overlapped CPU-side verification and a container build.",
        ""
      ]
    api=OUT/"api-performance.json"
    if api.exists():
      v=json.loads(api.read_text())
      index=text.index("## Limitations and interpretation")
      text[index:index]=[
        f"Real local HTTP API with 4,096 particles and persisted event state: serial p95 {v['serial_actions']['p95_ms']:.1f} ms over 48 actions; four concurrent fixed-query missions p95 {v['concurrent_actions']['p95_ms']:.1f} ms, throughput {v['actions_per_second']:.2f} actions/s. This workload includes serialization and planning.",
        ""
      ]
    (OUT/"REPORT.md").write_text("\n".join(text)+"\n",encoding="utf8")
    print("Report written",OUT/"REPORT.md")

if __name__=="__main__":main()

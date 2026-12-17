# ADRIFT experimental report

Run **0707cd40184cce8c**. 512 archived 2025 scenarios, one per WMO identifier.

## Data and training

Processed 55,753,902 recorded positions and retained 54,535,059 validated positions. The benchmark samples from the deterministic 5,000-window test partition. Training used 50,000 training windows, 5,000 validation windows and 2,000 calibration windows. Neural models trained on cuda across two initialization seeds.

The validation likelihood selected the neural checkpoints. Spread calibration uses only 2024 data. All outcomes below use 2025 held-out positions. Search outcomes quantify a conditional-independent simulated sensor on archived fixes. The archived timestamps cannot establish real-time availability.

## Forecast quality

| Model | ADE (km) | FDE (km) | Energy (km) | 90% ellipse coverage | Mean ellipse area (km²) |
|---|---:|---:|---:|---:|---:|
| stationary | 14.54 | 27.28 | 10.77 | 89.8% | 3034.6 |
| velocity | 10.95 | 22.39 | 8.12 | 90.8% | 2050.5 |
| damped | 9.13 | 18.16 | 6.85 | 90.8% | 1629.2 |
| boosted | 8.09 | 16.44 | 6.00 | 90.7% | 1160.0 |
| tcn | 7.70 | 15.82 | 5.56 | 89.6% | 936.0 |
| physics | 8.76 | 17.72 | 6.44 | 90.6% | 1263.1 |
| raw | 8.76 | 17.72 | 6.42 | 84.9% | 886.3 |

The lowest mean displacement error belongs to **tcn**. The lowest energy score belongs to **tcn**. A narrow average ellipse is useful only in combination with adequate coverage.

## Search effectiveness

| Strategy | Cases | Mean detection probability | 95% interval | Mean distance (km) | Mean scans attempted |
|---|---:|---:|---:|---:|---:|
| coherent | 512 | 28.04% | 25.49%–30.80% | 87.2 | 9.92 |
| shuffled | 512 | 23.75% | 20.72%–27.08% | 43.5 | 10.14 |
| independent | 512 | 22.10% | 19.16%–25.21% | 37.2 | 10.17 |
| greedy | 512 | 26.34% | 23.74%–29.00% | 85.6 | 10.06 |
| pursuit | 512 | 22.03% | 19.03%–25.17% | 27.3 | 10.08 |
| square | 512 | 12.00% | 10.24%–13.83% | 96.0 | 11.15 |
| sweep | 512 | 7.55% | 6.02%–9.09% | 96.0 | 11.45 |
| damped_coherent | 512 | 28.41% | 25.37%–31.48% | 81.1 | 9.79 |
| damped_shuffled | 512 | 22.79% | 19.85%–25.96% | 30.2 | 10.05 |
| raw | 128 | 27.21% | 21.82%–32.85% | 85.5 | 9.92 |
| particles128 | 128 | 29.05% | 23.65%–34.70% | 83.7 | 9.85 |
| speed4 | 128 | 25.72% | 19.87%–31.48% | 46.9 | 10.08 |
| radius4 | 128 | 55.27% | 48.57%–61.60% | 93.7 | 7.64 |
| horizon2 | 128 | 26.43% | 20.95%–31.70% | 87.3 | 10.00 |

**Predeclared primary comparison:** coherent minus shuffled = +4.29 percentage points (paired bootstrap 95% interval +1.95 to +6.60). The interval excludes zero.

The shuffled method permutes assignments independently at every hour, retaining the same per-hour marginals. Both methods use the same search algorithm and sensor parameters. The analytic independent policy integrates over hourly marginals directly, providing a comparison to finite-particle shuffling.
Under the shared 96 km maximum budget, coherent search traveled 87.2 km on average and shuffled search 43.5 km. These policies used different amounts of their allowed travel. The primary result concerns effectiveness under a shared maximum budget, and does not establish an improvement per kilometer. The damped coherent baseline achieved a slightly higher point estimate than the learned physics model, underscoring the importance of the planner and strong baselines.

Sensitivity rows use the first 128 frozen cases. Their absolute scores should be interpreted against their paired coherent differences in the JSON results. The sensor-radius sensitivity changes the detection capability itself. It estimates the consequence of an assumption, rather than a policy improvement.

## Exploratory equal-distance comparison

After observing the different travel distances in the primary comparison, both planners were rerun on the same frozen scenarios using only eight full-speed actions. Each policy traveled exactly 96 km along the all-miss branch.

Coherent search achieved 27.33% and shuffled search 27.55%. The paired difference was -0.22 pp (95% interval -2.23 to +1.78).

This exploratory comparison provides no clear evidence of a benefit from trajectory coherence when both strategies are forced to travel the full distance. The original result remains evidence of improved simulated detection under a common *maximum* travel budget. Movement choices and the amount of allowed travel used appear to contribute to that effect. Full-speed-only actions also change the available search geometry, so the comparison cannot establish a causal mediation effect of distance alone.

## Subgroup results

| Group | Cases | Physics ADE (km) | Coherent–shuffled difference (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| unseen | 110 | 8.27 | +7.76 | +2.45 to +13.08 |
| seen | 402 | 8.89 | +3.34 | +0.74 to +5.82 |
| high latitude | 78 | 8.81 | +11.09 | +4.57 to +17.72 |
| tropics | 152 | 7.99 | +5.66 | +1.62 to +10.02 |
| fast | 70 | 14.34 | +5.15 | +0.57 to +10.27 |
| slow | 442 | 7.87 | +4.15 | +1.54 to +6.69 |

Unseen identifiers are absent from the retained earlier partitions. Geographic and motion subgroup results are descriptive, and their intervals are not adjusted for multiple comparisons.

## Systems performance

- 4,096-particle planner median 60.0 ms, p95 83.3 ms, across 96 proposals on validation trajectories with a stochastic baseline cloud.
- DuckDB aggregate over 7,752,958 rows, median 100.1 ms across four executions. This is a local repeated aggregate query, not network ingestion throughput.
- Performance-process peak RSS 375 MiB.
- Corruption rejection, failed-download nonpromotion, atomic retry and persisted-state replay were verified.

The headless browser used the software SwiftShader renderer at 1440×900. Across 59 frame intervals during scripted orbit, the median was 66.6 ms (15.0 FPS) and p95 was 100.0 ms. The planned 60 FPS target has not been established on the physical GPU. The mission engine uses 4,096 particles while the viewport renders a labeled subset of paths.

## Limitations

The geographic exclusion uses coarse public land polygons, so small islands may be omitted. A single simulated search craft, fixed hourly scanning, a simplified radial sensor and archive-time causality are research assumptions. No actual rescue or recovery operations were conducted. The 2025 cohort requires complete archived trajectories and offshore sites, which limits generalization to disrupted or nearshore tracks. The two-seed checkpoint choice does not quantify full training-seed uncertainty.

## Evidence-backed resume bullets

- Engineered a resumable NetCDF-to-Parquet data pipeline validating 54.5 million real ocean observations and materializing 75,000 nonoverlapping forecasting windows across four temporal partitions.
- Trained six probabilistic forecasting methods, including a physics-informed low-rank mixture network, and measured forecast performance across 512 held-out buoy trajectories.
- Implemented Bayesian posterior updates and receding-horizon search with 83.3 ms p95 planning latency for 4,096 particles on consumer hardware.
- Designed a controlled experiment preserving hourly forecast marginals, estimating a +4.29 pp detection-probability difference with paired bootstrap intervals.

The raw outcomes, freeze manifest and model artifacts are archived alongside this report. Run python report.py after evaluate.py and benchmark.py to reproduce the tables.

# ADRIFT 2.0 experimental report

**[Independent review](../../docs/REVIEW.md)** found two hash passes in the primary sample selection where the protocol specified one. The original results below are preserved. Applying the written rule in an exploratory sensitivity analysis yielded +2.56 pp (95% interval +0.93 to +4.20).

Primary confirmation run **3291d2582d2d23fe**, 512 unique WMO identifiers from January–March 2026.
Supplementary April run **0e1a44d3d7530a40**, 128 unique identifiers. April archive is partial.

## Data and training

The 2017–2025 archive contains 54,535,059 validated positions. The four new monthly files contain 2,278,307 raw and 2,278,011 validated positions. Wind forecasts are archived NOAA GFS 10 m wind components sampled at the final known buoy location. Publication timestamps were checked against forecast initialization. Drogued buoy strain is a continuous imperfect instrument signal.

| Split | Windows | IDs | Complete wind histories | Strain availability |
|---|---:|---:|---:|---:|
| train | 60,000 | 2,421 | 5,215 | 96.3% |
| val | 5,000 | 997 | 939 | 96.4% |
| cal | 5,000 | 1,090 | 923 | 96.1% |
| dev | 5,000 | 972 | 923 | 96.6% |
| confirm | 867 | 867 | 867 | 95.4% |
| extra | 3,776 | 744 | 3,776 | 96.3% |

Downloaded 4,007 range-validated forecast objects. Cached GRIB messages total 629 MB. Matched four-way feature ablation and ridge baseline use 5,215 training, 939 validation and 923 calibration windows. All neural finalists used three initialization seeds. Shared trajectory-only checkpoint was preserved. Models were selected on 2023 validation energy and calibrated on 2024.

Locked primary model **joint_full**. Development path-energy scores are recorded in selection.json. Confirmation outcomes did not select the model.

## Forecasting confirmation

| Model | ADE (km) | FDE (km) | 6h | 12h | 24h | Full-path energy | Variogram | 90% coverage | Area km² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stationary | 13.54 | 25.14 | 5.10 | 9.29 | 17.33 | 68.39 | 0.920 | 91.4% | 3046.8 |
| velocity | 11.09 | 22.21 | 3.75 | 7.32 | 13.92 | 57.26 | 0.964 | 90.5% | 2043.8 |
| damped | 8.82 | 17.85 | 2.93 | 5.73 | 11.15 | 47.36 | 0.782 | 91.3% | 1622.6 |
| boosted | 7.64 | 15.32 | 2.40 | 5.10 | 9.64 | 40.34 | 0.649 | 92.1% | 1164.5 |
| tcn | 7.21 | 14.78 | 1.99 | 4.68 | 9.18 | 37.72 | 0.685 | 92.7% | 1062.6 |
| physics | 8.49 | 17.48 | 2.37 | 5.52 | 10.89 | 44.81 | 0.708 | 91.2% | 1291.4 |
| joint_pretrain | 7.94 | 15.74 | 2.81 | 5.40 | 9.89 | 41.08 | 0.629 | 89.5% | 1021.8 |
| joint_tcn | 7.80 | 15.46 | 2.64 | 5.33 | 9.74 | 40.73 | 0.643 | 89.2% | 1003.8 |
| joint | 7.84 | 15.65 | 2.79 | 5.32 | 9.76 | 40.76 | 0.623 | 89.8% | 1069.1 |
| joint_strain | 7.84 | 15.66 | 2.79 | 5.32 | 9.76 | 40.77 | 0.624 | 89.8% | 1070.4 |
| joint_wind | 7.57 | 14.94 | 2.73 | 5.24 | 9.41 | 38.59 | 0.599 | 90.1% | 920.4 |
| joint_full | 7.54 | 14.87 | 2.72 | 5.19 | 9.38 | 38.43 | 0.598 | 89.8% | 877.1 |
| linear_env | 7.78 | 15.42 | 2.58 | 5.35 | 9.74 | 40.54 | 0.633 | 91.3% | 1045.2 |

The strongest legacy point forecast in this cohort was tcn. Selected-model minus legacy ADE difference +0.33 km (paired descriptive interval +0.04 to +0.60). The four matched environmental variants isolate the contribution of wind and strain when training membership and initialization are shared.
Wind and strain reduced matched joint-model ADE from 7.84 to 7.54 km. The stronger legacy TCN retained lower ADE and full-path energy. The 10% forecast improvement ambition was not achieved.

## Flagship observation-policy confirmation

A single binary directional sensor reports the side of a line with symmetric 85% reliability. The query costs one sensing opportunity, is stationary and can occur once. Each policy uses the same maximum 96 km travel and 12 hourly observations. The actual archived trajectory is hidden from the planner. Both possible answers are integrated against the truth-side likelihood. Adaptive uses a three-step approximate value comparison, not an exact full-horizon POMDP solution.

| Policy | Simulated detection | 95% paired-case interval | Expected travel km | Expected sensing slots | Query reached probability |
|---|---:|---:|---:|---:|---:|
| no_query_coherent | 33.54% | 30.72%–36.33% | 67.98 | 9.46 | 0.00% |
| no_query_independent | 27.01% | 23.89%–30.25% | 29.19 | 9.84 | 0.00% |
| fixed_coherent | 34.00% | 31.32%–36.59% | 62.44 | 9.58 | 80.47% |
| fixed_independent | 26.39% | 23.32%–29.55% | 28.82 | 9.91 | 81.79% |
| blind_coherent | 32.12% | 29.43%–34.80% | 63.74 | 9.65 | 80.47% |
| random_coherent | 35.63% | 32.87%–38.23% | 61.19 | 9.49 | 79.90% |
| entropy_coherent | 35.72% | 32.92%–38.52% | 60.88 | 9.49 | 80.47% |
| adaptive_coherent | 35.68% | 32.90%–38.33% | 61.11 | 9.50 | 78.26% |
| adaptive_independent | 27.01% | 23.89%–30.25% | 29.19 | 9.84 | 0.00% |
| greedy_coherent | 34.26% | 31.35%–37.17% | 66.96 | 9.48 | 0.00% |
| mppi_coherent | 32.08% | 29.07%–35.12% | 62.08 | 9.62 | 0.00% |

**Original primary adaptive − fixed:** +1.68 pp, 95% interval +0.18 to +3.15. Approximate spatial/time block-resampling sensitivity +0.12 to +3.18 pp.
Adaptive probability of reaching a query 78.26%. Secondary coherent − independent no-query difference +6.53 pp (+4.33 to +8.89). April primary difference +0.50 pp (-2.72 to +3.75).
The entropy heuristic slightly exceeded adaptive detection in the primary cohort, and random query scheduling was very close. The primary contrast supports the adaptive policy relative to the fixed directional query. It establishes no superiority over those stronger controls. The partial April supplement shares 69 buoy IDs with the primary cohort and is inconclusive.

An interval spanning zero provides no clear evidence of superiority. Secondary intervals are descriptive and lack multiplicity adjustment. Expected travel differs despite a shared cap. The adaptive policy is compared against both fixed and no-query controls. The historical v1 equal-distance null result remains documented.

## Exploratory resource controls

Executed 16 development cases with all 72 budget/wait/half-speed/horizon/representation combinations, alongside 11 observation policies. Each result includes actual expected travel and detection. These small 2025 cohorts inform mechanism investigation, not confirmation.

4096-particle no-query planner, 96 decisions across eight separate development cases: median 63.1 ms, p95 85.3 ms. The 50 ms p95 target was not attained in this run.

Hardware orbit test at 1440×900 with 4,096 trajectories used ANGLE (Intel, Intel(R) UHD Graphics (0x0000A788) Direct3D11 vs_5_0 ps_5_0, D3D11). Three 30-second samples had 1800, 1800, 1801 drawn frames, median intervals of 16.7, 16.7, 16.7 ms. These are intervals between WebGL draw submissions. GPU completion time and NVIDIA rendering performance were not measured. The run overlapped CPU-side verification and a container build.

Real local HTTP API with 4,096 particles and persisted event state: serial p95 160.8 ms over 48 actions; four concurrent fixed-query missions p95 104.8 ms, throughput 52.33 actions/s. This workload includes serialization and planning.

## Limitations and interpretation

- The primary data source has hourly rounded fix timestamps and no reception-time metadata. Wind issue timestamps are independently checked.
- The hypothetical directional query is a controlled value-of-information experiment. It is not an operational maritime sensor model.
- Offshore eligibility depends on coarse land polygons. Complete histories and futures limit generalization to real missing-data episodes.
- Archived wind at the last known point is a coarse forcing approximation. Regional RTOFS current integration, SST and wave sensitivity remain future work.
- The public app exposes a compact development-case archive, including truth for explicit reveal. Planning kernels do not receive the archived truth.
- Four calibration levels summarize per-hour ellipses. They do not imply joint path coverage. The full-path energy and variogram scores assess additional aspects of dependence.

## Evidence-based resume bullets

- Built a causal geospatial feature pipeline combining over 56 million validated buoy fixes with 4,007 archived weather forecast range objects and hash-verified source provenance.
- Trained three-seed probabilistic trajectory models using wind and instrument-state ablations, evaluating 512 fresh held-out buoy trajectories with 13 forecast variants.
- Implemented contingent Bayesian search with one noisy information query, comparing 11 policies and 72 controlled resource configurations. Measured 85.3 ms p95 at 4,096 particles.
- Shipped a public WebGL instrument with a deterministic browser worker and cross-language Python/TypeScript parity tests, interactive probability slices, synchronized counterfactual views and recoverable mission state.

See the raw per-case records, frozen model selection, artifact hashes and protocol for reproducibility. The public site is an educational research demonstration.

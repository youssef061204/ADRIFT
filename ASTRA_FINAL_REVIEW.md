
# ADRIFT 2.0 independent review handoff

Implementation commit **cbc32520644d13430177e8bc129b4c2c4d4d8c39**. The final metadata-only handoff commit follows this commit.

- Repository [youssef061204/ADRIFT](https://github.com/youssef061204/ADRIFT)
- Public app [ADRIFT 2.0](https://youssef061204.github.io/ADRIFT/)
- Local app http://127.0.0.1:8765
- Original baseline Git tag `v1.0.0`
- Research report `artifacts/v2/REPORT.md`
- Demonstration `web/demo-v2/adrift-v2.mp4` (50.00 s, 1440×900 H.264)

## Evidence to independently inspect

| Claim | Evidence |
|---|---|
| 56,813,070 validated source observations | v1 manifest, v2 dataset manifest, four added monthly source records |
| 4,007 archived GFS range objects | environment-receipts.json, local data/v2/gfs cache |
| Causal winds | per-window wind_published and wind_mask arrays, archived receipts and validation tests |
| 13 forecast variants | artifacts/v2/models, metrics.json, confirmation per-case records |
| 512 fresh cases | artifacts/v2/runs/3291d2582d2d23fe/freeze.json and individual rows |
| 128 partial-April supplementary cases | artifacts/v2/runs/0e1a44d3d7530a40/ |
| Primary information-policy difference | adaptive 35.68%, fixed 34.00%, +1.68 pp [0.18,3.15] |
| Block sensitivity | +0.12 to +3.18 pp |
| Matched environmental result | joint 7.84 km ADE, full 7.54 km; TCN 7.21 km remains best |
| Planner latency | development-controls.json, 85.3 ms p95 |
| Local HTTP latency | api-performance.json, 160.8 ms serial p95, 104.8 ms four simultaneous fixed-query missions in recorded workload |
| Hardware rendering | hardware-metrics.json, Intel UHD D3D11, 1,800/1,800/1,801 drawn frames over three 30 s orbit trials |
| Browser parity | node web/scripts/parity.mjs; 48 decisions, maximum weight error 6.71e-8 |
| Verification | artifacts/v2/verification.json, 52 Python tests and 3 local browser tests, GitHub CI, Docker smoke |

## Reproduction

Run from repository root with the existing local dataset and virtual environment.

```powershell
.venv/Scripts/python.exe -m adrift verify-data
.venv/Scripts/python.exe -m adrift verify-release
.venv/Scripts/python.exe -m pytest -q
pnpm --dir web build
pnpm --dir web test
node web/scripts/parity.mjs
.venv/Scripts/python.exe -m adrift.api_benchmark
docker compose build
```

The dataset is intentionally excluded from Git. Full preparation and training commands are in README.md. The public release includes 12 development case bundles with 4,096 particles, source attribution and actual deterministic browser computation. GitHub Pages has no private API or external paid runtime.

The primary model was chosen by lowest matched 2023 validation full-path energy, documented in selection.json before running 2026 evaluation. The final model is joint_full. Both frozen runs include archived exact source bytes for the hashed code. Select sampled case IDs from freeze.json, reconstruct the same predictor and sensor policy, and compare stored per-case values. V1 checkpoint hashes are in the original frozen manifest. Source bytes are preserved via .gitattributes.

## Key research limitations and deviations to scrutinize

1. The primary +1.68 pp difference applies to a fixed-query comparator and common maximum travel/sensing resources. Entropy achieved 35.72% versus adaptive 35.68%, and random query scheduling 35.63%. The supplementary April interval includes zero. Report no dominance over stronger query controls.
2. The environmental ablation improves matched joint forecasts by about 3.9% ADE, while the legacy TCN remains stronger. The 10% improvement target was missed. Forecast uncertainty areas and coverage must be compared jointly.
3. Wind values were sampled at the final known fix. Actual future weather, currents and telemetry reception timestamps were not used. RTOFS regional current fusion, SST, wave experiments and multi-vessel planning remain deferred. The public archive's April period is partial.
4. The primary sample is one window per WMO. 867 eligible Jan–Mar IDs exist, capped at 512 by registered hash order. Confidence intervals resample ID-paired differences with an approximate geographical/month block sensitivity. Secondary results lack multiplicity adjustment. The 16-case factorial is exploratory and underpowered.
5. Query likelihood is a deliberately simulated, symmetric 85%-reliable binary channel. One stationary query consumes a scan slot. Real buoy fixes enter only the evaluation environment. Public bundle truth is inspectable in developer tools because the laboratory is intentionally client-side.
6. Planning implements finite-horizon beam, greedy and sampling-based comparison. A small exact no-query oracle tests optimization. Full perfect-information oracle on real missions, repeated shuffled-seed sensitivity, and complete sensor reliability sweep were not implemented in this release.
7. The 85.3 ms standalone planner p95 missed the 50 ms target. The optimized API caches decisions and uses compare-and-swap event commits. Earlier timing in api-performance-before.json was recorded under concurrent browser/other workload, so its ratio to the final timing is not a controlled causal speedup.
8. The physical renderer was Intel UHD, not RTX 5050. The 60 drawn frames/s observation measures draw activity intervals, not GPU execution or completed display frames. Other CPU verification and Docker build overlapped the measurement.
9. V2 browser uses persistent renderer and position buffers, common camera and common weighted-bin scale. It provides browser worker inference over exported precomputed ensembles; neural training and prediction generation remain in Python. Local API is separate from public worker interactions, with parity tested on four small deterministic control cases.
10. Data preparation is resumable through cached GFS objects and original month Parquet. The v2 split enrichment writes each split atomically, not a fully granular distributed pipeline. Review checksum provenance and model selection reproducibility.
11. The previous plan's ONNX browser inference, regional ocean model, broad hardware/GPU profiling, advanced exact oracle and all robustness matrices were scoped out or left for follow-up. Missing/noisy history diagnostics were completed on validation and stored in model metrics. Do not imply completion of these deferred work items.
12. No paid service was used. The GitHub repository and Pages site were published with the user's explicit authorization.

## Requested final independent review

Audit the source and actual public site, independently reproduce a stratified sample of frozen primary and supplementary rows (without tuning on them), compare GitHub HEAD/Pages workflow, inspect both answer branches visually, check the source-vintage manifest against cached objects and test browser reload recovery. Verify the expected detection and travel formulas, query objective and calibration metrics. Identify reproducibility, statistical, performance, security and UI defects with evidence. Repair material defects on a review branch or as separate commits with tests. Preserve original runs and clearly distinguish new exploratory outcomes.

[Independent review completed](docs/REVIEW.md). The original figures reproduced. The review identified a sampling deviation and reports a separate single-pass sensitivity analysis.

# ADRIFT 2.0

ADRIFT forecasts where a drifting buoy will go and plans the boat route most likely to find it.

**[Recover a buoy](https://youssef061204.github.io/ADRIFT/recover.html)** · [Live forecasts](https://youssef061204.github.io/ADRIFT/live.html) · [Simulator](https://youssef061204.github.io/ADRIFT/)

Research buoys go quiet, break loose and have to be fetched. Paste the last positions, say where the boat is, and ADRIFT returns a search route as a GPX file for a chartplotter. It runs in the browser.

**Tested on 867 real buoys it had never planned for:** a simulated boat that started searching 12 hours after the last position came within 1 km of **67%** of them. Following the buoy's recent speed found 44%, and circling its last position found 34%. [Method and full results](docs/RECOVERY.md).

![ADRIFT 2.0 Probability Ocean](web/demo-v2/02-probability.png)

[Watch the 50-second implementation demonstration](web/demo-v2/adrift-v2.mp4) · [Counterfactual observation branches](web/demo-v2/04-branches.png)

The simulator runs a deterministic search planner in a Web Worker over precomputed ensembles from real historical research buoy trajectories. It offers a three-dimensional probability field, adjustable forecast time slices, movement budgets, a hypothetical noisy directional query, alternative observation branches and recorded truth reveal.

The research pipeline trains compact correlated velocity models using archived NOAA wind forecasts and available drogue-strain indicators. Primary confirmation uses January–March 2026 data, selected independently of outcomes. The earlier 2025 benchmark is development-informed.

## Live forecasts

**[Live forecast page](https://youssef061204.github.io/ADRIFT/live.html)**

Once a day a GitHub Actions job reads [NOAA's OSMC feed](https://osmc.noaa.gov/erddap/tabledap/OSMC_30day.html), forecasts 36 hours ahead for every buoy with a recent, complete track, and commits the result to the [`live-log` branch](https://github.com/youssef061204/ADRIFT/tree/live-log). About 60 hours later it scores that forecast against the reported positions and against constant velocity.

- Only hours starting at least one hour after publication are scored.
- Forecast and score files are only ever added. Each file's SHA-256 is chained in `ledger.jsonl`, and the ledger is attested in Sigstore's public log. `python -m adrift.live verify <log directory>` rechecks every file and rebuilds the summary.
- Missed days stay visible as missed.
- Each forecast's `code` field names the commit that made it. On 27 December 2026 commit messages on `main` were edited, which changed the IDs but no files: `634d0cf` is now `604218e`, and `6778b75` is now `a12e55a`. The published forecasts and their attestations were not touched, so they keep the old IDs.
- The forecaster is the legacy TCN, because it had the lowest confirmation error. It does not use wind.
- The feed does not say whether a buoy still has its drogue, so live error can differ from the archived results.

## Research results

**[Independent review](docs/REVIEW.md)** found that the original sample used two hash passes where the protocol described one. A separate exploratory analysis applying the written rule found +2.56 percentage points (95% interval +0.93 to +4.20). The table retains the original results.

| Measurement | Result |
|---|---:|
| Validated real buoy positions through April 2026 | 56,813,070 |
| Archived causal weather forecast objects | 4,007 |
| Fresh January–March 2026 confirmation cases | 512 |
| April supplementary cases | 128 |
| Forecast variants | 13 |
| Adaptive query detection | 35.68% |
| Fixed query detection | 34.00% |
| Original paired difference | +1.68 pp (95% CI +0.18 to +3.15) |
| 4,096-particle planning p95 | 85.3 ms |

The entropy-based query heuristic scored 35.72%. Random scheduling scored 35.63%. The partial April supplement shares 69 buoy IDs with the original sample. Its interval spans zero. Environmental wind and strain improved the matched joint forecast from 7.84 to 7.54 km ADE, while the legacy TCN retained the best ADE of 7.21 km.

Read the [ADRIFT 2.0 research report](artifacts/v2/REPORT.md) for all results and limitations.

## Reproduce

On Windows, run `./Start-ADRIFT.ps1` to launch the bundled interactive application and local API. The full research data workflow is optional for using the application.

```powershell
# Use a separate checkout for retraining, which replaces saved models and summaries.
# Local dependencies
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# Prepare original positions if absent
.venv/Scripts/python.exe data_pipeline.py
# Additional measurements and archived winds
.venv/Scripts/python.exe -m adrift.data bootstrap
.venv/Scripts/python.exe -m adrift.data wind --splits train --days-per-month 7
.venv/Scripts/python.exe -m adrift.data wind --splits val cal dev --days-per-month 5
.venv/Scripts/python.exe -m adrift.data wind --splits confirm extra --days-per-month 0
# Train and calibrate only on historical training/validation/calibration data
.venv/Scripts/python.exe -m adrift.training --dataset data --models joint joint_tcn --epochs 5 --seeds 42 123 7291 --limit 40000 --val-limit 512 --cal-limit 1000
Copy-Item artifacts/v2/models/joint.pt artifacts/v2/models/joint_pretrain.pt
Copy-Item artifacts/v2/models/joint_calibration.npz artifacts/v2/models/joint_pretrain_calibration.npz
.venv/Scripts/python.exe -m adrift.training --models joint joint_strain joint_wind joint_full linear_env --matched --initialize artifacts/v2/models/joint_pretrain.pt --epochs 4 --seeds 42 123 7291 --batch 256 --limit 6000 --val-limit 1000 --cal-limit 1000
# See artifacts/v2/selection.json for the frozen model choice.
.venv/Scripts/python.exe -m adrift.evaluation --split confirm --primary joint_full --models stationary velocity damped boosted tcn physics joint_pretrain joint_tcn joint joint_strain joint_wind joint_full linear_env
.venv/Scripts/python.exe -m adrift.evaluation --split extra --primary joint_full --models stationary velocity damped boosted tcn physics joint_pretrain joint_tcn joint joint_strain joint_wind joint_full linear_env
.venv/Scripts/python.exe -m adrift.development
.venv/Scripts/python.exe -m adrift.release --model joint_full --count 12 --particles 4096
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
.venv/Scripts/python.exe -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

Open http://127.0.0.1:8765. The repository contains ready-to-use research case bundles, so the browser can run before training or downloading datasets. For the local transactional research API as well, use `python -m uvicorn app:app --host 127.0.0.1 --port 8765` instead of the static HTTP server.

## Research and verification

- [Registered confirmation protocol](experiments/protocols/confirmatory.json)
- [Environmental data manifest](artifacts/v2/dataset-manifest.json)
- [Source-vintage receipts](artifacts/v2/environment-receipts.json)
- [Development controls and planner timings](artifacts/v2/development-controls.json)
- [Model training metrics](artifacts/v2/models/metrics.json)
- [Archived v1 report](artifacts/REPORT.md)
- [Data attribution and license](NOTICE)
- [Decision log](docs/DECISIONS.md)
- [Frontend hardware benchmark](web/demo-v2/hardware-metrics.json)

At 1440×900, the 4,096-particle renderer submitted approximately 60 drawn frames per second across three 30-second orbit sessions on Intel UHD Graphics through ANGLE D3D11. The NVIDIA GPU was used for neural training. GPU execution duration was not measured by the frame-interval experiment.

Run `python -m pytest -q`, `pnpm --dir web build`, `node web/scripts/parity.mjs`, and `pnpm --dir web test` with the local server running.

The public site is educational research using a simulated radial detection sensor and a hypothetical 85%-reliable binary directional channel. The data archive uses rounded timestamps. The wind field is sampled at the last observed location and comes from an archived forecast issued before initialization. Actual recovery operations and real-time transmission availability require further validation.

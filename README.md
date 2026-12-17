# ADRIFT 2.0

An interactive research instrument for forecasting drifting ocean buoys and choosing search actions under uncertain information.

**Live application** · https://youssef061204.github.io/ADRIFT/

![ADRIFT 1.0 archived preview](web/demo/02-mission.png)

The browser runs a deterministic search planner in a Web Worker over precomputed ensembles from real historical research buoy trajectories. It offers a three-dimensional probability field, adjustable forecast time slices, movement budgets, a hypothetical noisy directional query, alternative observation branches and recorded truth reveal.

The research pipeline trains compact correlated velocity models using archived NOAA wind forecasts and available drogue-strain indicators. Primary confirmation uses January–March 2026 data, selected independently of outcomes. The earlier 2025 benchmark is development-informed.

## Reproduce

```powershell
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
.venv/Scripts/python.exe -m adrift.training --models joint joint_tcn --epochs 6 --seeds 42 123 7291 --limit 40000 --val-limit 512 --cal-limit 1000
# Preserve the pretrained joint checkpoint and its calibration under joint_pretrain.*
.venv/Scripts/python.exe -m adrift.training --models joint joint_strain joint_wind joint_full linear_env --matched --initialize artifacts/v2/models/joint_pretrain.pt --epochs 4 --seeds 42 123 7291 --batch 256 --limit 6000 --val-limit 1000 --cal-limit 1000
# See artifacts/v2/selection.json for the frozen model choice.
.venv/Scripts/python.exe -m adrift.evaluation --split confirm --primary joint_full --models stationary velocity damped boosted tcn physics joint_pretrain joint_tcn joint joint_strain joint_wind joint_full linear_env
.venv/Scripts/python.exe -m adrift.development
.venv/Scripts/python.exe -m adrift.release --model joint_full --count 12 --particles 4096
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
.venv/Scripts/python.exe -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

Open http://127.0.0.1:8765. The repository contains ready-to-use research case bundles, so the browser can run before training or downloading datasets.

## Research and verification

- [Registered confirmation protocol](experiments/protocols/confirmatory.json)
- [Environmental data manifest](artifacts/v2/dataset-manifest.json)
- [Source-vintage receipts](artifacts/v2/environment-receipts.json)
- [Development controls and planner timings](artifacts/v2/development-controls.json)
- [Model training metrics](artifacts/v2/models/metrics.json)
- [Archived v1 report](artifacts/REPORT.md)
- [Data attribution and license](NOTICE)
- [Decision log](docs/DECISIONS.md)

Run `python -m pytest -q`, `pnpm --dir web build`, `node web/scripts/parity.mjs`, and `pnpm --dir web test` with the local server running.

The public site is educational research using a simulated radial detection sensor and a hypothetical 85%-reliable binary directional channel. The data archive uses rounded timestamps. The wind field is sampled at the last observed location and comes from an archived forecast issued before initialization. Actual recovery operations and real-time transmission availability require further validation.

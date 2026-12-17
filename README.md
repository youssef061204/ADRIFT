# ADRIFT

An interactive research laboratory for probabilistic ocean-drifter forecasting and autonomous search.

![ADRIFT Mission Control showing sampled future trajectories and ranked search waypoints](web/demo/02-mission.png)

ADRIFT replays recorded scientific buoy trajectories. After a simulated communications blackout, a search craft has twelve hourly moves to detect the missing buoy. Forecast ensembles represent alternative futures, and each missed scan changes the probability assigned to those futures. The planner searches over feasible movement sequences before committing to its next waypoint.

The research question is whether retaining the associations between positions at successive forecast hours improves decisions when hourly marginal distributions are identical.

## Launch

On Windows, install Python 3.12 through uv, Node 24 and pnpm, then run:

```powershell
.\Start-ADRIFT.ps1
```

The launcher prepares absent data and trained artifacts, builds the frontend and starts the local API. With a fresh archive and GPU environment, allow time for the archive download, model training and experiments. Open http://127.0.0.1:8765.

The commands can also be run separately using the same Python environment:

```powershell
uv venv --python 3.12
uv pip install -r requirements-lock.txt
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe data_pipeline.py
.venv/Scripts/python.exe train.py
.venv/Scripts/python.exe evaluate.py
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
.venv/Scripts/python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765
```

For CPU-only systems install PyTorch from its CPU wheel index. Run `train.py --cpu --small` for a development smoke experiment. The complete benchmark uses the default training configuration.

Use `train.py --resume` with the same training options to recover an interrupted run. Resume validates the source split hashes and training configuration. The completed evaluation includes the exact original training and scoring sources in its run folder.

The Docker Compose configuration runs the CPU-backed application with already prepared data and model artifacts mounted from the host. Run `docker compose up --build` from the repository root.

The container image was built and smoke-tested with real data and trained model artifacts. If the Windows launcher is already serving port 8765, close that server before launching Compose.

## Explore

- **Observatory** displays archived tracks on a geographic globe.
- **Mission Control** shows sampled trajectory forecasts, posterior weights, selected and candidate waypoints, and accumulated detection probability.
- **Parallel Worlds** compares policies starting from a shared historical scenario and permits branching from an earlier decision.
- **Research Lab** displays the results of the locked evaluation when they are available.

Watch the [30-second demonstration](web/demo/adrift-demo.mp4). The [demonstration screenshots](web/demo/) illustrate the real mission sequence, from archived buoy selection through posterior updating, comparison and historical reveal. Use `pnpm --dir web demo` against the running local app to reproduce the capture.

## Measured results

| Measurement | Result |
|---|---:|
| Validated real observations | 54,535,059 |
| Unique held-out replay scenarios | 512 |
| TCN 36-hour average displacement error | 7.70 km |
| Coherent search mean simulated detection probability | 28.04% |
| Time-shuffled search mean simulated detection probability | 23.75% |
| Paired difference with 95% bootstrap interval | +4.29 pp (+1.95 to +6.60) |
| Planner p95 latency, 4,096 particles | 83.3 ms |

Both planners received the same maximum distance and scan budget. The coherent planner used 87.2 km on average while shuffled search used 43.5 km. Damped stochastic forecasting with coherent search achieved 28.41% detection probability. The strongest point forecast was the temporal CNN, with 89.6% empirical ellipse coverage after calibration.

A follow-up exploratory run forced both planners to travel 96 km using only full-speed actions. Coherent search reached 27.33% detection probability and shuffled search 27.55%, a difference of −0.22 pp (95% interval −2.23 to +1.78). This does not establish a coherence advantage at equal actual distance. The primary result measures effectiveness under the same maximum distance and scan budget.

See the [experimental report](artifacts/REPORT.md) for results, uncertainty intervals, sensitivity runs and limitations. All detection results are simulated against real historical positions.

## Data and methodology

The [Scripps Global Drifter Program](https://erddap.ldl.ucsd.edu/erddap/files/GDP_DMP_Position/) provides hourly observations. ADRIFT processed 55,753,902 records across 108 months from 2017–2025, validating 54,535,059 and selecting 75,000 nonoverlapping windows of 84 contiguous fixes. Each window includes 48 hours of input and 36 future hours. Data attribution and redistribution conditions are in [NOTICE](NOTICE).

The source includes rounded timestamps with minimal quality control. Ingestion rejects invalid coordinates, conflicted timestamps, gaps and jumps, converts positions to local WGS84 azimuthal distance coordinates, and retains offshore windows. The shoreline exclusion uses Natural Earth 1:110m polygons, which omit small features. Source hashes and partition statistics are in the dataset manifest.

| Partition | Years | Windows |
|---|---|---:|
| Training | 2017–2022 | 60,000 |
| Validation | 2023 | 5,000 |
| Calibration | 2024 | 5,000 |
| Test | 2025 | 5,000 |

The architecture includes stationary, constant velocity, stochastic damped velocity, boosted regression, temporal CNN and a physics-informed mixture model. The latter predicts a mixture of correlated velocity sequences around a damped inertial-rotation prior. Held-out calibration scales the forecast spread to address ellipse coverage.

The [evaluation protocol](protocol.json) specifies the primary comparison, seed and sensitivity experiments before evaluation. Test scenarios are selected deterministically, at most one per drifter ID. Each strategy gets the same scan times, movement constraints and sensor assumptions. At every scan the planner conditions on a miss, and detection probability is computed on the actual archived path as one minus the product of the conditional miss probabilities.

These are educational historical simulations. Real transmissions, winds, currents, sea state, navigation constraints, detection physics and operational decisions would require additional data and validation. The model learns from recorded positions and does not reconstruct a complete ocean current field. The sensor model and vessel movement are simulated.

## Architecture

```mermaid
flowchart LR
    S[Monthly NetCDF files] --> P[Validated Parquet]
    P --> W[Versioned trajectory windows]
    W --> T[Forecast training]
    T --> C[Calibration]
    C --> E[Sampled trajectories]
    E --> A[Search engine]
    A --> M[Mission API and SQLite events]
    M --> V[React and Three.js]
    W --> B[Archived truth evaluator]
    A --> B
    B --> R[Experiment report]
    R --> V
```

## Verification

```powershell
.venv/Scripts/python.exe -m pytest -q
pnpm --dir web build
pnpm --dir web test
```

The backend exposes versioned REST routes and a reconnectable event WebSocket. The frontend consumes the same numerical search implementation used by the benchmark.

The local verification suite passed 29 Python tests, two Playwright tests, the production frontend build, and a real-data Docker smoke test. Detailed verification evidence is in [artifacts/verification.json](artifacts/verification.json).

The evaluator verifies dataset hashes, records source and model hashes, stores individual scenario outcomes and resumes from completed cases. See `artifacts/results.json` and the corresponding run folder for measured results.

The post-primary equal-distance comparison is reproducible with `python equal_distance.py`. Generate the experimental report with `python report.py` after the data manifest and performance artifacts are available.

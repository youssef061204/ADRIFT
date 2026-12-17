# ADRIFT project state

- Data pipeline succeeded for all 108 files, 55,753,902 raw rows, 54,535,059 validated. Selected 75,000 disjoint windows across chronological partitions.
- Protocol is registered in protocol.json. Do not select models or adjust research hypotheses on final test.
- Forecast training and calibration completed with 24 neural epochs on CUDA. Six calibrated forecast methods and raw physics variant are available.
- Search starts at the last known location at hour 24, scans at forecast hours 25–36, and assumes failure at each scan for conditional planning. Ground truth only enters scoring.
- Offshore filter uses Natural Earth 1:110m coastlines. Small islands and hazards omitted by that source remain a limitation.
- Final evaluation completed in run 0707cd40184cce8c. Coherent search scores 28.04%, shuffled 23.75%, difference +4.29 percentage points (95% paired interval +1.95 to +6.60). Frozen source snapshot and hashes verified. TCN has the lowest ADE, damped coherent search narrowly leads the physics coherent point estimate.
- Exploratory full-speed-only experiment completed on all 512 frozen cases, both policies at 96 km. Coherent 27.33%, shuffled 27.55%, difference -0.22 pp (95% paired interval -2.23 to +1.78). Evidence supports common-budget performance, no established strict-distance advantage.
- Data corruption recovery, deterministic branch/replay, 4,096-particle planning latency and training resume tested. Report in artifacts/REPORT.md.
- All 29 Python tests pass, and two Playwright tests verify the real desktop/mobile app and all 12 synchronized scans plus automatic reveal. Final screenshot set and 30-second MP4 in web/demo. Video captures the initial primary-benchmark report; updated Research Lab screenshots include the exploratory result.
- Software-rendered Chromium measured 15.0 median FPS while orbiting. Hardware GPU rendering remains unmeasured.
- Local API and UI are running at http://127.0.0.1:8765. Docker Compose image built successfully and a separate CPU container passed real-data inference, frontend, payload and benchmark-report smoke checks.

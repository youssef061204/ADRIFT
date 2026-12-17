# ADRIFT 2.0 project state

- ADRIFT 1.0 preserved in published tag v1.0.0 and archived frozen runs.
- ADRIFT 2.0 environmental dataset built and verified. 56,813,070 validated observations total. 4,007 weather forecast range objects cached; 5,215 matched training, 939 validation, 923 calibration, 867 distinct fresh confirmation candidates and 3,776 April windows.
- Thirteen forecast variants evaluated. Three-seed matched ablation and ridge complete. joint_full chosen before final evaluation using matched validation path energy.
- Confirmation run 3291d2582d2d23fe completed over 512 IDs. Adaptive 35.68%, fixed 34.00%; +1.68 pp paired 95% CI +0.18 to +3.15. Entropy heuristic 35.72%. Legacy TCN lowest ADE 7.21 km. April 128-case replication inconclusive.
- Development controls: 16 independent WMO IDs, 72 resource/action combinations plus 11 policies. no-query 4,096-particle p95 85.3 ms.
- Browser planner uses actual exported development forecasts, persistent shared WebGL context, probability histogram, synchronized comparisons, noisy query branches and session recovery. 48 Python/TypeScript parity steps.
- Hardware observation: Intel UHD D3D11, 4,096 trajectories, 1440×900, 1,800/1,800/1,801 drawn frames over three 30-second trials; these measure draw intervals, not GPU completion duration.
- Verification: 52 Python tests, three browser tests locally, public deployment and browser workflow. Docker build and real mission smoke passed. Evidence and 50-second demonstration in artifacts/v2 and web/demo-v2.
- Repository: https://github.com/youssef061204/ADRIFT
- Public: https://youssef061204.github.io/ADRIFT/
- [Independent review completed](docs/REVIEW.md). Original two-pass selection differs from the written protocol. Exploratory single-pass comparison +2.56 pp (95% interval +0.93 to +4.20).

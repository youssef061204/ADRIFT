# Research and engineering decisions

- Preserve v1 source, runs, models and tag. Use separate `data/v2` and `artifacts/v2`.
- Confirmation uses a fresh 2026 period, with one WMO per primary case. Prior 2025 results inform development.
- Wind joins use archived GFS forecast vintages. Missing fields carry a mask, with matched comparisons on covered rows.
- One noisy binary observation consumes one hourly detection opportunity. Its two outcomes can be integrated exactly on a hidden recorded trajectory.
- Public deployment uses GitHub Pages and local worker computation over exported real predictions. Local research training remains Python/CUDA.
- The user authorized publication to the existing public ADRIFT repository and free hosting. Raw archives and runtime databases are excluded.

# Independent review of ADRIFT 2.0

Reviewed release `42d92ca` on 17 December 2026. The published numbers reproduce. **The January to March cohort differs from the written selection protocol.** The evidence supports a limited comparison with the fixed directional query under the simulator. It does not establish a benefit over the entropy heuristic or random scheduling, or predict actual maritime recovery rates.

## Selection and statistical interpretation

| Cohort | Distinct buoys | Adaptive | Fixed | Paired difference in percentage points, 95% interval |
|---|---:|---:|---:|---:|
| Original two-pass selection | 512 | 35.68% | 34.00% | +1.68 [+0.18, +3.15] |
| Single-pass sensitivity, exploratory | 512 | 34.26% | 31.69% | +2.56 [+0.93, +4.20] |
| Partial April supplement | 128 | 33.92% | 33.42% | +0.50 [-2.72, +3.75] |

The [protocol](../experiments/protocols/confirmatory.json) specifies ascending SHA-256 of `WMO:origin`, taking the first window for each buoy up to 512. I rebuilt 13,838 eligible windows from the three monthly files. In [data preparation](../adrift/data.py), the release first took one window per buoy by hashing `WMO:origin:adrift-v2`. [Evaluation](../adrift/evaluation.py) then applied the documented hash to these 867 windows. Neither ordering uses scores. The two-pass procedure gives each buoy one entry in the final ranking. With a single pass, buoys with more windows have more chances to rank early. The selections share 303 buoy IDs and only 37 exact windows.

I applied the written rule to the full window pool after seeing the original results. The [separate analysis](../adrift/sensitivity.py) uses the existing joint_full checkpoint, calibration, 512 particles, both original policies and seed 7291 plus the row index in the full window pool. Reindexing also changes Monte Carlo draws. This is a sensitivity analysis with overlapping data, not an independent confirmation or an estimate of the isolated effect of changing the hash. [Case scores](../artifacts/v2/review/single-pass.json) and [38 additional weather receipts](../artifacts/v2/review/receipts.json) are separate from both original runs. Differences use unrounded scores.

I recomputed the paired means and percentile intervals using 5,000 resamples. The original geographic sensitivity used 162 occupied blocks of 20 degrees latitude by 30 degrees longitude and fixed 30-day periods since the Unix epoch. Its interval was +0.12 to +3.18 points. Nearby blocks can still be dependent. April shares 69 buoy IDs with the primary cohort. The entropy heuristic scored 35.72% and random scheduling 35.63% in the original cohort. Secondary comparisons are descriptive.

## Evidence and limits

- Matched the original monthly file hashes and summed manifest counts for 54,535,059 validated fixes. Reprocessed four additional months for a combined 56,813,070. Verified six split hashes, all 4,007 cached GRIB range hashes and lengths, and both bracketing lead receipts for every available wind hour. The latest recorded object timestamp was at or before the origin. These are archive timestamps. Real transmission and ingestion delays remain unknown.
- Matched both run identifiers, archived source bytes, local checkpoint hashes including training states, legacy model hashes and recorded selection scores. The lowest matched validation path energy was 37.17 for joint_full. Published freezes reference unpublished optimizer states and rely on the earlier freeze for legacy models. The protocol and outcomes were published together. The repository cannot independently establish the time of model selection or registration.
- Recomputed every forecast summary, policy mean and cost from 640 rows. Replayed the first frozen case in each month and hemisphere with all 13 predictors and 11 policies. January to March indices were 740, 729, 139, 82, 323 and 628. April indices were 45 and 2735. All metrics agreed within relative tolerance 1e-6 and absolute tolerance 1e-7. This replay uses the original prediction and planning functions. Separate analytic tests check scoring and calibration.
- For each scan, detection adds the probability of reaching the scan times its hit probability. Expected travel adds the same reach probability times distance, including travel to a successful scan. Query branches use the true simulated channel for evaluation and the forecast posterior for decisions. A query consumes one slot and zero travel. Adaptive compares a three-slot beam scan rollout with two answer-weighted shorter rollouts. Pruning can discard good routes. The sampling comparator scores feasible prefixes when later actions exceed budget. Neither method proves optimality.
- The 90% ellipse uses the two-dimensional chi-square threshold on squared Mahalanobis distance. Coverage averages hourly indicators. The selected model covered 89.8% with average area 877 km², versus 92.7% and 1,063 km² for the legacy TCN. The TCN also had lower ADE and path energy. Energy uses disjoint particle pairs. The evaluation variogram uses coordinate-wise square-root increments at lags 1, 3, 6, 12 and 24 hours. Training diagnostics use a different definition.
- Reviewed the recorded timing summaries. The standalone 85.3 ms p95 misses the 50 ms target. Serial and concurrent HTTP workloads used different policies. Rendering counts draw intervals on Intel UHD. No fresh hardware benchmark or controlled speedup claim is made here.

## Application changes

Editing a draft could change the budget stored for an existing mission. Active settings now follow the running mission. Saved history omits large weight arrays and rebuilds the posterior from events. Rewind can cross the answer fork, revisiting Parallel preserves both answers, and revealing truth disables branching. Blocked storage no longer prevents startup. The two views identify the selected answer and which world supplies telemetry. The research page discloses selection differences and pairs coverage with ellipse area.

The local server checks browser origins for mutations and event sockets. Keep it bound to loopback. This check does not authenticate local clients. Public Pages serves static bundles with inspectable truth, and checksums detect corruption only relative to the supplied metadata.

## Reproduce

Run from the repository root with the original data cache and dependencies. The first command needs only tracked evidence and Python dependencies. The full audit reads local caches. The sensitivity command may download additional archived GFS ranges and writes outputs under `data/review`.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_review.py
.venv/Scripts/python.exe -m adrift.audit
.venv/Scripts/python.exe -m adrift.sensitivity
```

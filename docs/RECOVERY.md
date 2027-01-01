# Recovering a drifting buoy

The [recovery page](https://youssef061204.github.io/ADRIFT/recover.html) takes a buoy's last positions and a boat's position, speed and time. It returns the route most likely to bring the buoy into sight, as a table and a GPX file. Positions stay in the browser.

## How it works

1. **Forecast.** With a track covering the last 48 hours, it runs the same trained network that publishes the [daily live forecasts](https://youssef061204.github.io/ADRIFT/live.html). The browser version matches the Python one to within 1 metre on test tracks. With fewer positions it assumes the buoy keeps its recent speed, and says so.
2. **Possible drifts.** It draws 1,500 paths that spread out the way the forecast's errors do.
3. **Route.** It tries square spirals of different spacing, angle and shape around the moving forecast, and keeps the one that comes within sight of the most paths. The stops move with the expected drift, so the boat meets the water where it will be.

## Test

Each of 867 buoys from January to March 2026 was given one last position. The planner saw the 48 hours before it. A simulated boat then sailed the route, and the buoy's recorded track decided whether the boat came close enough.

- The boat sails at 8 knots (15 km/h) and searches for 8 hours.
- Both comparisons sail a square spiral with the usual spacing of twice the sighting distance. One follows the buoy's average speed over the last six hours. The other circles the last position.
- The planner was written and checked on 120 buoys from 2025, then run once on these.

| Search starts after | Sighting distance | ADRIFT | Recent speed | Last position | ADRIFT's own estimate |
|---|---|---:|---:|---:|---:|
| 6 hours | 1 km | **87.9%** | 68.7% | 53.3% | 86.6% |
| 6 hours | 2 km | **94.9%** | 84.0% | 75.4% | 95.5% |
| 12 hours | 1 km | **67.1%** | 44.1% | 33.9% | 60.9% |
| 12 hours | 2 km | **83.0%** | 65.5% | 53.1% | 79.5% |
| 24 hours | 1 km | **41.9%** | 22.4% | 17.4% | 30.4% |
| 24 hours | 2 km | **59.9%** | 37.7% | 31.1% | 48.0% |

At 12 hours and 1 km the gain over following the recent speed is 23.1 points (95% interval 19.5 to 26.6, resampling buoys). Planning a route around the recent speed, without the trained forecast, found 46.1%, so nearly all of the gain comes from the forecast. The page's estimate runs low for late searches.

Every result is in [test-2026q1.json](../artifacts/recovery/test-2026q1.json).

## Limits

- The boats are simulated. The buoy tracks are real.
- "Found" means coming within the sighting distance. A real crew can miss a buoy that close, especially at night or in waves.
- The network's forecasts had already been scored on buoys from the same three months, in an earlier study. The route planner had not been run on them.
- All test buoys were more than 100 km from land. Currents near a coast behave differently.
- The forecast doesn't use wind, and it ends 36 hours after the last position.
- This is not for finding people. Call the coast guard.

## Run it again

```sh
python -m adrift.browser tracks confirm confirm.json
node web/scripts/recovery_test.mjs confirm.json result.json
```

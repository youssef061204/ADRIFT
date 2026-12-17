"""Exploratory matched-distance experiment following the registered primary run."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import evaluate
import forecast
import search


def main():
    torch.set_num_threads(1)
    base = Path("artifacts/results.json")
    run = json.loads(base.read_text())["run"]
    freeze_path = Path("artifacts/runs") / run / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    output = freeze_path.parent / "matched-distance"
    output.mkdir(exist_ok=True)
    for name in ("data/manifest.json", "artifacts/models/physics.pt", "artifacts/models/calibration.pkl", "forecast.py", "search.py"):
        digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if digest != freeze["hashes"][name]:
            raise RuntimeError(f"Frozen input changed: {name}")
    manifest = json.loads(Path("data/manifest.json").read_text())
    if hashlib.sha256(Path("data/test.npz").read_bytes()).hexdigest() != manifest["splits"]["test"]["sha256"]:
        raise RuntimeError("Frozen test split changed")
    # Restrict both policies to the identical eight full-speed movement
    # primitives. Every mission travels 96 km along the all-miss branch.
    search.MOVES = search.directions.astype("f")
    with np.load("data/test.npz") as data:
        test = dict(data)
    rows = []
    with threadpool_limits(1):
        for j, i in enumerate(freeze["indices"]):
            path = output / f"{i}.json"
            if not path.exists():
                xy = test["xy"][i]
                seed = evaluate.SEED + i
                cloud = forecast.predict(xy[:48], test["lat"][i], test["lon"][i], test["time"][i],
                                         "physics", evaluate.CONFIG["particles"], seed)
                row = {"index": i}
                for strategy in ("coherent", "shuffled"):
                    route = search.simulate(search.ensemble(cloud, strategy, seed + 1), strategy)
                    distance = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
                    if not np.isclose(distance, 96, atol=1e-4):
                        raise RuntimeError(f"Unequal distance: {distance}")
                    row[strategy] = search.detection(xy[48:], route)
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(row))
                temp.replace(path)
            rows.append(json.loads(path.read_text()))
            if j % 64 == 0:
                print(j, len(freeze["indices"]), flush=True)
    summary = dict(
        registered_run=run,
        exploratory=True,
        count=len(rows),
        distance_km=96,
        coherent=evaluate.interval([r["coherent"] for r in rows]),
        shuffled=evaluate.interval([r["shuffled"] for r in rows]),
        difference=evaluate.interval([r["coherent"] - r["shuffled"] for r in rows]),
    )
    (output / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

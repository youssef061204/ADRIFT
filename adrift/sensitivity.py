"""Post-review sensitivity only. No writes to original caches or run folders."""
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import data
from .audit import ART, DATA, rank, sources, read
from .evaluation import interval
from .model import predict
from .planning_eval import evaluate_policy


def main():
    raw = sources()
    keys = list(zip(raw["id"], raw["time"]))
    indices = {key: i for i, key in enumerate(keys)}
    chosen = [indices[key] for key in rank(keys)[:512]]
    d = {k: a[chosen] for k, a in raw.items()}
    d["strain"], _ = data.strain_history(d)
    scratch = DATA.parent / "review"
    (scratch / "gfs").mkdir(parents=True, exist_ok=True)
    # Restrict the weather download cache to this sensitivity run.
    original = data.OUT
    try:
        data.OUT = scratch
        wind, receipts = weather(d, scratch)
    finally:
        data.OUT = original
    evaluate(chosen, d, wind, receipts, scratch)


def weather(d, scratch):
    original = {Path(r["file"]).name: r["receipt"]
                for r in read(ART / "environment-receipts.json")}
    wind = np.zeros((512, 36, 2), np.float32)
    receipts = {}
    cycles = np.unique(data.cycle_for(d["time"]))
    for cycle in cycles:
        for file in (DATA / "gfs").glob(f"{cycle}_*"):
            shutil.copyfile(file, scratch / "gfs" / file.name)
        idx, values, mask, published, failures = data.wind_for_cycle(d, int(cycle))
        if failures or not mask.all() or (published > d["time"][idx, None]).any():
            raise RuntimeError((cycle, failures))
        wind[idx] = values
    for receipt in sorted((scratch / "gfs").glob("*.json")):
        record = read(receipt)
        if record["cycle"] in cycles and receipt.name not in original:
            receipts[receipt.name] = record
        elif receipt.name in original and original[receipt.name] != record:
            raise RuntimeError(f"Original receipt changed: {receipt.name}")
    return wind, receipts


def evaluate(chosen, d, wind, receipts, scratch):
    print(len(receipts), "additional weather receipts", flush=True)
    rows = []
    for j, i in enumerate(chosen):
        seed = 7291 + i
        xy = d["xy"][j]
        paths = predict(xy[:48], d["lat"][j], d["lon"][j], d["time"][j],
                        d["strain"][j], wind[j], np.ones(36, bool), "joint_full", 512, seed)
        row = dict(index=i, wmo=int(d["id"][j]), origin=int(d["time"][j]))
        for policy in ("adaptive", "fixed"):
            row[policy] = evaluate_policy(paths, xy[48:], policy, seed=seed)["score"]
        rows.append(row)
        if j % 64 == 0:
            print(j, flush=True)
    stats = interval([r["adaptive"] - r["fixed"] for r in rows])
    print(stats)
    for name, payload in (("single-pass", dict(exploratory=True, difference=stats, rows=rows)),
                          ("receipts", receipts)):
        (scratch / (name + ".json")).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()

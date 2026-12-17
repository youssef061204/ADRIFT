"""Read-only v2.0.0 review. Run python -m adrift.audit with the original caches."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
from threadpoolctl import threadpool_limits

import data_pipeline as pipeline
from .evaluation import forecast_metrics
from .model import predict
from .planning_eval import evaluate_case

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/v2"
DATA = ROOT / "data/v2"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    old = read(ROOT / "artifacts/dataset-manifest.json")
    legacy = read(ROOT / "artifacts/runs/0707cd40184cce8c/freeze.json")
    for name, expected in legacy["hashes"].items():
        if name.startswith("artifacts/models/"):
            assert digest(ROOT / name) == expected, name
    selection = read(ART / "selection.json")
    metrics = read(ART / "models/metrics.json")
    scores = {name: metrics[name]["validation_diagnostic"]["path_energy"]
              for name in selection["scores"]}
    assert scores == selection["scores"]
    assert min(scores, key=scores.get) == selection["primary"] == "joint_full"
    count = 0
    for split in old["splits"].values():
        for name, info in split["months"].items():
            assert digest(pipeline.RAW / name) == info["sha256"], name
            count += info["validated"]
    print("Original validated (manifest)", count)
    manifest = read(ART / "dataset-manifest.json")
    frames = []
    for split in ("confirm", "extra"):
        for month, info in manifest["splits"][split]["sources"].items():
            path = DATA / "raw" / f"sensors-Dn_{month}.nc"
            assert digest(path) == info["sha256"]
            frame, stats = pipeline.read_month(path, 2026, int(month[-2:]))
            assert all(info[k] == v for k, v in stats.items())
            count += len(frame)
            if split == "confirm":
                frames.append(frame)
    print("Total validated", count)
    raw, _ = pipeline.windows(pl.concat(frames).sort(["id", "time"]),
                              pipeline.land_tree(pipeline.RAW / "land.zip"))
    return raw


def winds():
    receipts = {}
    for item in read(ART / "environment-receipts.json"):
        path = DATA / item["file"]
        r = read(path)
        assert r == item["receipt"] and digest(path.with_suffix(".grib")) == r["sha256"]
        assert path.with_suffix(".grib").stat().st_size == r["ranges"][-1][1] - r["ranges"][0][0] + 1
        receipts[r["cycle"], r["lead"]] = r["published"]
    meta = read(ART / "dataset-manifest.json")
    assert len(receipts) == meta["gfs_receipts"]
    for name, info in meta["splits"].items():
        path = DATA / (name + ".npz")
        assert digest(path) == info["sha256"]
        with np.load(path) as d:
            i, h = np.where(d["wind_mask"])
            origin, issue = d["time"][i], d["wind_issue"][i]
            lead = (origin - issue) // 3600 + h + 1
            published = d["wind_published"][i, h]
            assert np.all(issue <= origin - 21600) and np.all(published <= origin)
            for c, l, t in zip(issue, lead, published):
                assert t == max(receipts[c, l // 6 * 6], receipts[c, (l + 5) // 6 * 6])
            print(name, len(i), "wind hours verified")


def rank(pairs, suffix=""):
    order = sorted(pairs, key=lambda p: hashlib.sha256(f"{p[0]}:{p[1]}{suffix}".encode()).digest())
    chosen = {}
    for pair in order:
        chosen.setdefault(pair[0], pair)
    return list(chosen.values())


def audit(key, raw):
    folder = ART / "runs" / key
    freeze = read(folder / "freeze.json")
    assert hashlib.sha256(json.dumps(freeze, sort_keys=True).encode()).hexdigest()[:16] == key
    for name, expected in freeze["hashes"].items():
        rel = name.replace(chr(92), "/")
        path = folder / "source" / rel
        if not path.exists():
            path = ROOT / rel
        if not path.exists() and rel.endswith("_resume.pt"):
            print("Unpublished training state", rel)
            continue
        assert digest(path) == expected, rel
    split = freeze["split"]
    with np.load(DATA / (split + ".npz")) as data:
        d = dict(data)
    pairs = list(zip(d["id"], d["time"]))
    rows = [read(folder / f"{idx}.json") for idx in freeze["indices"]]
    selected = [(r["wmo"], r["time"]) for r in rows]
    assert freeze["primary"] == "joint_full"
    assert selected == rank(pairs)[:512 if split == "confirm" else 128]
    if split == "confirm":
        assert pairs == rank(raw, ":adrift-v2")
        literal = rank(raw)[:512]
        print(len(raw), "eligible windows, single-pass overlap",
              len(set(literal) & set(selected)), "windows",
              len({p[0] for p in literal} & {p[0] for p in selected}), "IDs")
    result = read(ART / f"{split}-results.json")
    assert result == read(folder / "results.json")
    assert result == read(ROOT / "web/public/bundles" / f"{split}-results.json")
    for section in ("models", "actual_cost"):
        source = "planning" if section == "actual_cost" else section
        for model, metrics in result[section].items():
            for metric, expected in metrics.items():
                values = [r[source][model][metric] for r in rows]
                assert abs(sum(values) / len(rows) - expected) < 1e-9
    for policy, summary in result["planning"].items():
        mean = sum(r["planning"][policy]["score"] for r in rows) / len(rows)
        assert abs(mean - summary["mean"]) < 1e-12
    diffs = np.array([r["planning"]["adaptive_coherent"]["score"] -
                      r["planning"]["fixed_coherent"]["score"] for r in rows])
    blocks = [f"{r['time']//2592000}:{int((r['lat']+90)//20)}:{int((r['lon']+180)//30)}" for r in rows]
    for label, groups in (("primary", [[v] for v in diffs]),
                          ("cluster_sensitivity", [diffs[np.array(blocks) == b] for b in sorted(set(blocks))])):
        draws = np.random.default_rng(7291).integers(len(groups), size=(5000, len(groups)))
        boot = np.array(list(map(sum, groups)))[draws].sum(1) / np.array(list(map(len, groups)))[draws].sum(1)
        stats = [diffs.mean(), *np.percentile(boot, [2.5, 97.5])]
        np.testing.assert_allclose(stats, [result[label][k] for k in ("mean", "low", "high")], atol=1e-12)
        print(split, label, len(groups), np.array(stats)*100)
    sample = {}
    for r in rows:
        assert pairs[r["index"]] == (r["wmo"], r["time"])
        sample.setdefault((datetime.fromtimestamp(r["time"], timezone.utc).month, r["lat"] >= 0), r)
    for row in sample.values():
        i = row["index"]
        truth = d["xy"][i, 48:]
        for model in freeze["models"]:
            paths = predict(d["xy"][i, :48], *(d[k][i] for k in ("lat", "lon", "time", "strain", "wind", "wind_mask")),
                            model, 512, 7291+i)
            for k, value in forecast_metrics(paths, truth).items():
                np.testing.assert_allclose(value, row["models"][model][k], rtol=1e-6, atol=1e-7)
            if model == freeze["primary"]:
                for policy, values in evaluate_case(paths, truth, 7291+i).items():
                    for k, value in values.items():
                        np.testing.assert_allclose(value, row["planning"][policy][k], rtol=1e-6, atol=1e-7)
        print(split, i, "replayed")
    return set(r["wmo"] for r in rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    with threadpool_limits(1):
        windows = sources()
        raw = list(zip(windows["id"], windows["time"]))
        confirm = audit("3291d2582d2d23fe", raw)
        extra = audit("0e1a44d3d7530a40", None)
        print("Shared WMOs", len(confirm & extra))
        winds()

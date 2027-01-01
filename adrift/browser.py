"""Export the forecaster for the recovery page and the recorded tracks that test it.

    python -m adrift.browser weights                 write web/public/recover/
    python -m adrift.browser tracks SPLIT OUT.json   one recorded track per buoy, for recovery_test.mjs
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import live

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/public/recover"


def weights():
    """Every layer as little-endian float32, with the constants and two worked examples."""
    import forecast as legacy
    net = legacy.load_model("tcn")
    OUT.mkdir(parents=True, exist_ok=True)
    layers, parts, offset = [], [], 0
    for name, value in net.state_dict().items():
        if name == "scale":
            continue
        raw = value.numpy().astype("<f4").ravel()
        layers.append(dict(name=name, shape=list(value.shape), offset=offset))
        parts.append(raw)
        offset += len(raw)
    (OUT / "model.bin").write_bytes(np.concatenate(parts).tobytes())
    saved = live.constants()
    hours = np.arange(-47, 1)[:, None]
    examples = []
    for lat, lon, at, xy in [
        (41.25, -52.5, 1767225600, np.hstack([hours * 1.1, hours * -.4 + np.sin(hours / 2.6) * 2 ])),
        (-38.0, 77.5, 1782864000, np.hstack([np.cos(hours / 4) * 3 - 3, hours * .2])),
    ]:
        xy = (xy - xy[-1]).astype(np.float32)
        mean, sd, _ = live.predict([xy], [lat], [lon], [at])
        examples.append(dict(lat=lat, lon=lon, time=at, xy=np.round(xy, 5).tolist(),
                             mean=np.round(mean[0], 4).tolist(), sd=np.round(sd[0], 4).tolist()))
    (OUT / "model.json").write_text(json.dumps(dict(
        scale=net.scale.item(), layers=layers, calibration=saved["tcn_calibration"],
        velocity_covariance=saved["velocity_covariance"])), encoding="utf8")
    (ROOT / "web/tests/recover-examples.json").write_text(json.dumps(examples), encoding="utf8")


def tracks(split, out, source=ROOT / "data/v2"):
    data = np.load(Path(source) / f"{split}.npz")
    _, first = np.unique(data["id"], return_index=True)
    mean, sd, _ = live.predict(data["xy"][first, :48], data["lat"][first], data["lon"][first], data["time"][first])
    Path(out).write_text(json.dumps([dict(
        id=int(data["id"][i]), lat=float(data["lat"][i]), lon=float(data["lon"][i]), time=int(data["time"][i]),
        xy=np.round(data["xy"][i].astype(float), 3).tolist(), mean=np.round(mean[k], 3).tolist(),
        sd=np.round(sd[k], 3).tolist()) for k, i in enumerate(first)]), encoding="utf8")
    print(len(first), "buoys")


if __name__ == "__main__":
    if sys.argv[1] == "weights":
        weights()
    else:
        tracks(*sys.argv[2:])

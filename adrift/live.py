"""Daily live forecasts of real drifting buoys, published before the outcome exists.

Files are append only. Every forecast and score is hashed into ledger.jsonl, and
each ledger line includes the hash of the line before it, so an edited, removed
or back-dated file breaks the chain.

    python -m adrift.live issue  LOG    write today's forecast (once per UTC day)
    python -m adrift.live score  LOG    score forecasts whose 36 hours have passed
    python -m adrift.live verify LOG    recheck every hash and rebuild summary.json
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONSTANTS = ROOT / "artifacts/live/constants.json"
FEED = "https://osmc.noaa.gov/erddap/tabledap/OSMC_30day.csv"
PLATFORM = "DRIFTING BUOYS (GENERIC)"
UTC = dt.timezone.utc
HOUR = 3600
HISTORY, HORIZON = 48, 36
MAX_AGE = 8            # hours since a buoy's last fix
MIN_FIXES = 44         # of the last 48 hourly fixes
MAX_STEP = 15.0        # km per hour, the limit used to build the training data
PUBLISH_MARGIN = HOUR  # hours scored must start at least this long after issue
SCORE_AFTER = 60 * HOUR
CHI90 = 4.605170186
MODELS = ("tcn", "velocity")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def iso(seconds):
    return dt.datetime.fromtimestamp(int(seconds), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def seconds(text):
    return int(dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def dump(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


# ---------------------------------------------------------------- the feed

def fetch(start, stop=None):
    query = ["platform_code,time,latitude,longitude", f'platform_type="{PLATFORM}"', f"time>={iso(start)}"]
    if stop:
        query.append(f"time<={iso(stop)}")
    url = FEED + "?" + "&".join(urllib.parse.quote(part, safe=",=") for part in query)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return url, response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(15 * 2 ** attempt)


def parse(raw):
    """{buoy: {hour: (lat, lon)}}. Off-hour and conflicting fixes are dropped."""
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))[1:]
    tracks, conflicts = {}, set()
    for row in rows:
        try:
            at, lat, lon = seconds(row["time"]), float(row["latitude"]), float(row["longitude"])
        except ValueError:
            continue
        hour = round(at / HOUR)
        if abs(at - hour * HOUR) > 60 or not (abs(lat) <= 90 and abs(lon) <= 360):
            continue
        point = (lat, (lon + 180) % 360 - 180)
        track = tracks.setdefault(row["platform_code"], {})
        if track.setdefault(hour, point) != point:
            conflicts.add((row["platform_code"], hour))
    for buoy, hour in conflicts:
        tracks[buoy].pop(hour, None)
    return tracks


def local(origin, points):
    """East/north kilometres from origin, the projection used in training."""
    from pyproj import Geod
    points = np.asarray(points, float)
    lat, lon = np.full(len(points), origin[0]), np.full(len(points), origin[1])
    azimuth, _, metres = Geod(ellps="WGS84").inv(lon, lat, points[:, 1], points[:, 0])
    angle = np.deg2rad(azimuth)
    return np.stack([np.sin(angle), np.cos(angle)], -1) * np.asarray(metres)[:, None] / 1000


def history(track, now):
    """48 hourly positions ending at the last fix, or the reason there are none."""
    known = sorted(h for h in track if h * HOUR <= now)
    if not known or now - known[-1] * HOUR > MAX_AGE * HOUR:
        return None, "no recent fix"
    last = known[-1]
    hours = np.arange(last - HISTORY + 1, last + 1)
    have = [h for h in hours if h in track]
    if len(have) < MIN_FIXES or hours[0] not in track:
        return None, "incomplete history"
    xy = local(track[last], [track[h] for h in have])
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(have)
    if steps.max() > MAX_STEP:
        return None, "implausible jump"
    if abs(track[last][0]) > 75:
        return None, "outside 75 degrees latitude"
    full = np.stack([np.interp(hours, have, xy[:, k]) for k in (0, 1)], -1)
    full[-1] = 0
    return (last, track[last], full.astype(np.float32), HISTORY - len(have)), None


# ---------------------------------------------------------------- the models

def build_constants():
    """Freeze calibrated spreads from the v1 models so the daily job needs no pickles."""
    import forecast as legacy
    factors, saved = legacy.calibration(), legacy.load_model("velocity")
    paths = saved["residuals"]["velocity"].cumsum(1)
    paths = (paths - paths.mean(0)) * factors["velocity"][None, :, None]
    covariance = np.einsum("nhi,nhj->hij", paths, paths) / (len(paths) - 1)
    CONSTANTS.parent.mkdir(parents=True, exist_ok=True)
    CONSTANTS.write_text(json.dumps(dict(
        source="artifacts/models/calibration.pkl and baselines.pkl, fitted on 2017-2024 only",
        tcn_calibration=[float(x) for x in factors["tcn"]],
        velocity_covariance=np.round(covariance, 5).tolist()), indent=1) + "\n", encoding="utf8")


def constants():
    return json.loads(CONSTANTS.read_text(encoding="utf8"))


def predict(xy, lat, lon, at):
    """TCN mean and standard deviation in km, and the constant velocity in km/h."""
    import torch
    import forecast as legacy
    velocity, context = legacy.features(np.asarray(xy), np.asarray(lat), np.asarray(lon), np.asarray(at))
    net = legacy.load_model("tcn")
    with torch.no_grad():
        mean, std = (part.numpy().reshape(-1, HORIZON, 2) * net.scale.item()
                     for part in net(torch.from_numpy(velocity), torch.from_numpy(context)))
    factor = np.asarray(constants()["tcn_calibration"])[None, :, None]
    return mean.cumsum(1), np.sqrt((std ** 2).cumsum(1)) * factor, velocity[:, -6:].mean(1)


# ---------------------------------------------------------------- the ledger

def ledger(log):
    path = log / "ledger.jsonl"
    return path.read_bytes().splitlines() if path.exists() else []


def append(log, kind, name, value):
    path = log / name
    if path.exists():
        raise FileExistsError(f"{name} is already published and cannot be replaced")
    raw, lines = dump(value), ledger(log)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    entry = dict(seq=len(lines), kind=kind, file=name, sha256=digest(raw),
                 prev=digest(lines[-1]) if lines else "0" * 64)
    with (log / "ledger.jsonl").open("ab") as out:
        out.write(dump(entry))


def verify(log):
    """Raise if any published file was changed, removed, added or reordered."""
    previous, listed = "0" * 64, set()
    for seq, line in enumerate(ledger(log)):
        entry = json.loads(line)
        if entry["seq"] != seq or entry["prev"] != previous:
            raise ValueError(f"Ledger broken at line {seq}")
        path = log / entry["file"]
        if not path.exists() or digest(path.read_bytes()) != entry["sha256"]:
            raise ValueError(f"{entry['file']} differs from its published hash")
        listed.add(entry["file"])
        previous = digest(line)
    found = {p.relative_to(log).as_posix() for kind in ("forecasts", "scores") for p in (log / kind).glob("*.json")}
    if found != listed:
        raise ValueError(f"Files missing from the ledger: {sorted(found - listed)}")
    return len(listed)


# ---------------------------------------------------------------- daily steps

def issue(log, now=None, raw=None):
    clock = now or int(time.time())
    date = iso(clock)[:10]
    name = f"forecasts/{date}.json"
    if (log / name).exists():
        print(f"{date} is already published")
        return None
    url = FEED
    if raw is None:
        url, raw = fetch(clock - 60 * HOUR)
    import data_pipeline
    from data_pipeline import land_tree, offshore
    land = data_pipeline.RAW / "land.zip"
    data_pipeline.download(data_pipeline.LAND, land)
    tree, skipped, ready = land_tree(land), {}, []
    for buoy, track in sorted(parse(raw).items()):
        found, reason = history(track, clock)
        if found and not offshore(np.array([found[1][0]]), np.array([found[1][1]]), tree)[0]:
            found, reason = None, "within 100 km of land"
        if found:
            ready.append((buoy, *found))
        else:
            skipped[reason] = skipped.get(reason, 0) + 1
    if not ready:
        raise RuntimeError(f"No usable buoys: {skipped}")
    mean, sd, velocity = predict([r[3] for r in ready], [r[2][0] for r in ready],
                                 [r[2][1] for r in ready], [r[1] * HOUR for r in ready])
    buoys = [dict(id=buoy, origin=iso(last * HOUR), lat=round(at[0], 4), lon=round(at[1], 4), interpolated=filled,
                  history=np.round(xy, 3).tolist(), tcn=np.round(mean[i], 3).tolist(),
                  tcn_sd=np.round(sd[i], 3).tolist(), velocity=np.round(velocity[i], 5).tolist())
             for i, (buoy, last, at, xy, filled) in enumerate(ready)]
    issued = now or int(time.time())
    append(log, "forecast", name, dict(
        schema=1, date=date, issued_at=iso(issued), scored_after=iso(issued + PUBLISH_MARGIN),
        horizon_hours=HORIZON, source=url, source_sha256=digest(raw),
        code=os.environ.get("GITHUB_SHA", "local"), run=os.environ.get("GITHUB_RUN_ID", "local"),
        model_sha256=digest((ROOT / "artifacts/models/tcn.pt").read_bytes()),
        constants_sha256=digest(CONSTANTS.read_bytes()),
        units="km east/north of each buoy's last fix; hourly from the hour after it",
        skipped=skipped, buoys=buoys))
    print(f"Published {date}: {len(buoys)} buoys, skipped {skipped}")
    return name


def score_buoy(buoy, cutoff, track, covariance):
    """Errors over hours after the cutoff that the feed later reported."""
    origin = round(seconds(buoy["origin"]) / HOUR)
    hours, truth, rejected, last = [], [], 0, (0, np.zeros(2))
    for k in range(1, HORIZON + 1):
        if origin + k not in track:
            continue
        point = local((buoy["lat"], buoy["lon"]), [track[origin + k]])[0]
        if np.linalg.norm(point - last[1]) / (k - last[0]) > MAX_STEP:
            rejected += 1
            continue
        last = (k, point)
        if (origin + k) * HOUR > cutoff:
            hours.append(k)
            truth.append(point)
    if not hours:
        return dict(id=buoy["id"], hours=0, rejected=rejected)
    at, truth = np.array(hours) - 1, np.array(truth)
    delta = dict(tcn=np.array(buoy["tcn"])[at] - truth,
                 velocity=np.array(buoy["velocity"]) * np.array(hours)[:, None] - truth)
    distance = dict(tcn=((delta["tcn"] / np.array(buoy["tcn_sd"])[at]) ** 2).sum(1),
                    velocity=np.einsum("hi,hij,hj->h", delta["velocity"], np.linalg.inv(covariance[at]), delta["velocity"]))
    result = dict(id=buoy["id"], hours=len(hours), rejected=rejected, last_hour=hours[-1],
                  truth=[[k, round(float(p[0]), 3), round(float(p[1]), 3)] for k, p in zip(hours, truth)])
    for model in MODELS:
        error = np.linalg.norm(delta[model], axis=1)
        result[model] = dict(ade=round(float(error.mean()), 4), final=round(float(error[-1]), 4),
                             covered=int((distance[model] <= CHI90).sum()))
    return result


def score(log, now=None, fetcher=fetch):
    now = now or int(time.time())
    covariance = np.array(constants()["velocity_covariance"])
    for path in sorted((log / "forecasts").glob("*.json")):
        forecast = json.loads(path.read_bytes())
        if (log / "scores" / path.name).exists() or now < seconds(forecast["issued_at"]) + SCORE_AFTER:
            continue
        first = min(seconds(b["origin"]) for b in forecast["buoys"])
        try:
            url, raw = fetcher(first, seconds(forecast["issued_at"]) + HORIZON * HOUR)
        except urllib.error.HTTPError as error:
            # The feed keeps 30 days. Past that, record the outcome as lost instead of retrying forever.
            if error.code != 404 or now < seconds(forecast["issued_at"]) + 28 * 24 * HOUR:
                raise
            url, raw = error.url, b""
        tracks, cutoff = parse(raw), seconds(forecast["scored_after"])
        buoys = [score_buoy(b, cutoff, tracks.get(b["id"], {}), covariance) for b in forecast["buoys"]]
        append(log, "score", f"scores/{path.name}", dict(
            schema=1, date=forecast["date"], scored_at=iso(now), forecast_sha256=digest(path.read_bytes()),
            source=url, source_sha256=digest(raw), buoys=buoys))
        print(f"Scored {forecast['date']}: {sum(b['hours'] > 0 for b in buoys)} of {len(buoys)} buoys")


def pooled(days):
    rows = [b for day in days for b in day["buoys"] if b["hours"]]
    if not rows:
        return None
    hours = sum(b["hours"] for b in rows)
    out = dict(forecasts=len(rows), hours=hours, buoys=len({b["id"] for b in rows}))
    for model in MODELS:
        out[model] = dict(ade=round(float(np.mean([b[model]["ade"] for b in rows])), 3),
                          coverage=round(sum(b[model]["covered"] for b in rows) / hours, 4))
    # Days share buoys, so resample whole buoys rather than single forecasts.
    groups = {}
    for b in rows:
        groups.setdefault(b["id"], []).append(b["tcn"]["ade"] - b["velocity"]["ade"])
    if len(groups) > 1:
        sums, counts = (np.array([f(g) for g in groups.values()]) for f in (sum, len))
        pick = np.random.default_rng(7291).integers(len(groups), size=(5000, len(groups)))
        low, high = np.quantile(sums[pick].sum(1) / counts[pick].sum(1), [.025, .975])
        out["difference"] = dict(mean=round(float(sums.sum() / counts.sum()), 3),
                                 low=round(float(low), 3), high=round(float(high), 3))
    return out


def summarize(log, now=None):
    now = now or int(time.time())
    issued = {p.stem: json.loads(p.read_bytes()) for p in sorted((log / "forecasts").glob("*.json"))}
    if not issued:
        return None
    scored = {p.stem: json.loads(p.read_bytes()) for p in sorted((log / "scores").glob("*.json"))}
    day, today, days = dt.date.fromisoformat(min(issued)), dt.datetime.fromtimestamp(now, UTC).date(), []
    while day <= today:
        key = day.isoformat()
        entry = dict(date=key, status="scored" if key in scored else "pending" if key in issued
                     else "due" if day == today else "missed")
        if key in issued:
            entry.update(issued_at=issued[key]["issued_at"], buoys=len(issued[key]["buoys"]),
                         sha256=digest((log / f"forecasts/{key}.json").read_bytes()))
        if key in scored:
            entry["score"] = pooled([scored[key]])
            entry["rolling7"] = pooled([scored[k] for k in scored
                                        if 0 <= (day - dt.date.fromisoformat(k)).days < 7])
            entry["unscored"] = sum(not b["hours"] for b in scored[key]["buoys"])
        days.append(entry)
        day += dt.timedelta(days=1)
    recent = [v for k, v in scored.items() if (today - dt.date.fromisoformat(k)).days <= 33]
    value = dict(updated_at=iso(now), first=min(issued), published=len(issued), scored=len(scored),
                 missed=sum(d["status"] == "missed" for d in days), all_time=pooled(list(scored.values())),
                 last30=pooled(recent), ledger_entries=len(ledger(log)),
                 ledger_head=digest(ledger(log)[-1]), days=days)
    # The one file that is rebuilt every run. It holds nothing the ledger does not.
    (log / "summary.json").write_bytes(dump(value))
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["constants", "issue", "score", "verify"])
    parser.add_argument("log", nargs="?", type=Path)
    args = parser.parse_args()
    if args.step == "constants":
        return build_constants()
    if not args.log:
        parser.error("Give the log directory")
    args.log.mkdir(parents=True, exist_ok=True)
    print(f"Ledger intact: {verify(args.log)} files")
    if args.step == "issue":
        issue(args.log)
    elif args.step == "score":
        score(args.log)
    verify(args.log)
    summarize(args.log)


if __name__ == "__main__":
    main()

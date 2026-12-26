"""Inputs for the wind and current study: what was known at each forecast origin.

    python -m adrift.currents wind SPLIT      GFS wind forecasts (as in ADRIFT 2.0)
    python -m adrift.currents ocean SPLIT     HYCOM surface currents around the last fix
    python -m adrift.currents test            untouched windows, May to November 2026

HYCOM currents are archived daily analyses, not archived forecasts. Each origin uses the 12:00
analysis valid at least 36 hours earlier, because that analysis is public within a day, and holds
it constant over the forecast. NOAA's RTOFS bucket does keep old forecasts, but its global surface
currents only come in 437 MB archives per forecast hour, too large for hundreds of days.

Everything is written to data/v3. The ADRIFT 2.0 files in data/v2 are only read.
"""
import argparse
import concurrent.futures
import hashlib
import json
import sqlite3
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

import data_pipeline as v1
from adrift import data as v2

OUT = v1.DATA / "v3"
HOUR, DAY = 3600, 86400
EPOCH = 946684800  # 2000-01-01, HYCOM's time origin
DELAY = 36 * HOUR
BASE = "https://tds.hycom.org/thredds/dodsC/"
GOFS, ESPC = "GLBy0.08/expt_93.0/uv3z", "ESPC-D-V02/"
PATCH = 7  # points each way, about a quarter of a degree apart
SIZES = {"train": 10000, "val": 2000, "cal": 1000}
FIRST = 1617235200  # 2021-04-01, the first archived wind forecasts


def get(url, timeout=60):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(3 * 2 ** attempt)


def arrays(raw, kinds):
    """Decode the plain arrays of an OPeNDAP binary reply."""
    at, out = raw.index(b"\nData:\n") + 7, []
    for kind in kinds:
        count = int.from_bytes(raw[at:at + 4], "big")
        size = {"i2": 4, "f8": 8}[kind]  # 16-bit values travel as 32-bit
        out.append(np.frombuffer(raw[at + 8:at + 8 + count * size], ">i4" if kind == "i2" else ">f8"))
        at += 8 + count * size
    return out


def time_index(dataset, count):
    path = OUT / "hycom" / (hashlib.sha256(dataset.encode()).hexdigest()[:10] + ".npy")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        hours, = arrays(get(f"{BASE}{dataset}.dods?time%5B0:1:{count - 1}%5D"), ["f8"])
        np.save(path, np.rint(hours).astype(np.int64) * HOUR + EPOCH)
    return {int(t): i for i, t in enumerate(np.load(path))}


def dimension(dataset):
    text = get(f"{BASE}{dataset}.dds").decode()
    return int(text.split("time[time = ")[1].split("]")[0])


def valid_time(origin):
    """Latest 12:00 UTC analysis that is at least DELAY old."""
    return (int(origin) - DELAY - 12 * HOUR) // DAY * DAY + 12 * HOUR


class Ocean:
    def __init__(self):
        self.times = {}
        for name in (GOFS, ESPC + "u3z", ESPC + "v3z"):
            self.times[name] = time_index(name, dimension(name))
        (OUT / "hycom").mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(OUT / "hycom/patches.sqlite", check_same_thread=False)
        self.cache.execute("CREATE TABLE IF NOT EXISTS patches (key TEXT PRIMARY KEY, value BLOB)")
        self.lock = threading.Lock()

    def patch(self, lat, lon, origin):
        """(2, PATCH, PATCH) m/s, south to north and west to east, or None."""
        at = valid_time(origin)
        y, x = round((lat + 80) / .04), round((lon % 360) / .08) % 4500
        half = PATCH // 2
        if not (half * 6 <= y <= 4250 - half * 6 and half * 3 <= x < 4500 - half * 3):
            return None
        box = f"[0][{y - half * 6}:6:{y + half * 6}][{x - half * 3}:3:{x + half * 3}]"
        key = f"{at}{box}"
        with self.lock:
            row = self.cache.execute("SELECT value FROM patches WHERE key=?", (key,)).fetchone()
        if row:
            values = np.frombuffer(row[0], np.int16)
        else:
            def ask(dataset, *names):
                index = self.times[dataset].get(at)
                if index is None:
                    return None
                query = ",".join(f"{n}.{n}[{index}]{box}" for n in names)
                return arrays(get(f"{BASE}{dataset}.dods?" + urllib.parse.quote(query, safe=",.:")), ["i2"] * len(names))
            parts = ask(GOFS, "water_u", "water_v")
            if parts is None:
                u, v = ask(ESPC + "u3z", "water_u"), ask(ESPC + "v3z", "water_v")
                if u is None or v is None:
                    return None
                parts = [u[0], v[0]]
            values = np.concatenate(parts).astype(np.int16)
            with self.lock, self.cache:
                self.cache.execute("INSERT OR REPLACE INTO patches VALUES (?,?)", (key, values.tobytes()))
        values = values.reshape(2, PATCH, PATCH)
        centre = values[:, half, half]
        if (centre == -30000).any():
            return None
        # Land points take the value at the buoy so that they add no false gradient.
        return (np.where(values == -30000, centre[:, None, None], values) * .001).astype(np.float32)


def base(split):
    """The rows this study uses. Splits by year are unchanged from ADRIFT 2.0."""
    path = OUT / f"{split}.npz"
    if path.exists():
        with np.load(path) as source:
            return dict(source)
    with np.load(v2.OUT / f"{split}.npz") as source:
        data = dict(source)
    late = np.flatnonzero(data["time"] >= FIRST + 2 * DAY)
    rank = [v2.hash_key(data["id"][i], data["time"][i]) for i in late]
    # Rows that already have wind first, then a hash order that ignores outcomes.
    order = sorted(range(len(late)), key=lambda j: (not data["wind_mask"][late[j]].all(), rank[j]))
    keep = np.sort(late[order[:SIZES[split]]])
    if split == "train":
        keep = np.sort(np.concatenate([keep, np.setdiff1d(np.arange(len(data["id"])), late)]))
    data = {k: data[k][keep] for k in ("xy", "lat", "lon", "id", "time", "wind", "wind_mask", "wind_published")}
    data["ocean"] = np.zeros((len(keep), 2, PATCH, PATCH), np.float32)
    data["ocean_mask"] = np.zeros(len(keep), bool)
    OUT.mkdir(parents=True, exist_ok=True)
    v2.atomic_npz(path, **data)
    return data


def wind(split):
    data = base(split)
    todo = (data["time"] >= FIRST + 2 * DAY) & ~data["wind_mask"].all(1)
    cycles = np.unique(v2.cycle_for(data["time"][todo]))
    print(split, "wind cycles to fetch", len(cycles), flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for n, (index, w, m, p, failed) in enumerate(pool.map(lambda c: v2.wind_for_cycle(data, c), cycles)):
            data["wind"][index], data["wind_mask"][index], data["wind_published"][index] = w, m, p
            if n % 50 == 49:
                print(split, n + 1, "failed leads" if failed else "", flush=True)
    return {k: data[k] for k in ("wind", "wind_mask", "wind_published")}


def ocean(split):
    data, source = base(split), Ocean()
    rows = np.flatnonzero(data["time"] >= FIRST + 2 * DAY)
    failures, start = 0, time.time()

    def one(i):
        try:
            return i, source.patch(data["lat"][i], data["lon"][i], data["time"][i])
        except (OSError, ValueError) as error:
            return i, error
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for n, (i, value) in enumerate(pool.map(one, rows)):
            if isinstance(value, Exception):
                failures += 1
            elif value is not None:
                data["ocean"][i], data["ocean_mask"][i] = value, True
            if n % 500 == 499:
                print(split, n + 1, "of", len(rows), "failures", failures, round(time.time() - start), "s", flush=True)
    print(split, "ocean", int(data["ocean_mask"].sum()), "of", len(rows), "failures", failures, flush=True)
    return {k: data[k] for k in ("ocean", "ocean_mask")}


def test_windows():
    """One origin per buoy per month from NOAA's archive, chosen by hash and never by outcome."""
    from adrift.live import MAX_STEP, PLATFORM, history, local, parse
    from data_pipeline import land_tree, offshore
    tree, rows, counts = land_tree(v1.RAW / "land.zip"), [], {}
    raw = OUT / "osmc"
    raw.mkdir(parents=True, exist_ok=True)
    for month in range(5, 12):
        start = np.datetime64(f"2026-{month:02d}-01T00", "s").astype(int)
        stop = np.datetime64(f"2026-{month + 1:02d}-01T00", "s").astype(int)
        tracks, digests = {}, {}
        for begin in range(int(start), int(stop), 5 * DAY):
            path = raw / f"{begin}.csv"
            if not path.exists():
                end = min(begin + 5 * DAY, int(stop)) - 1
                query = ["platform_code,time,latitude,longitude", f'platform_type="{PLATFORM}"',
                         f"time>={np.datetime64(begin, 's')}Z", f"time<={np.datetime64(end, 's')}Z"]
                url = "https://osmc.noaa.gov/erddap/tabledap/OSMC_flattened.csv?" + "&".join(
                    urllib.parse.quote(q, safe=",=") for q in query)
                path.write_bytes(get(url, 180))
            digests[path.name] = v1.sha(path)
            for buoy, track in parse(path.read_bytes()).items():
                tracks.setdefault(buoy, {}).update(track)
        count = 0
        for buoy, track in sorted(tracks.items()):
            hours = sorted(track, key=lambda h: v2.hash_key(buoy, h * HOUR))
            for last in hours[:200]:
                # Every hour of the 84 is required, exactly as in the earlier test sets.
                if any(last + k not in track for k in range(-47, 37)):
                    continue
                past = {h: p for h, p in track.items() if h <= last}
                found, _ = history(past, last * HOUR)
                if not found or not offshore(np.array([found[1][0]]), np.array([found[1][1]]), tree)[0]:
                    continue
                xy = local(track[last], [track[last + k] for k in range(-47, 37)])
                if np.linalg.norm(np.diff(xy, axis=0), axis=1).max() > MAX_STEP:
                    continue
                rows.append((xy, *track[last], buoy, last * HOUR))
                count += 1
                break
        counts[f"2026-{month:02d}"] = dict(windows=count, files=digests)
        print(month, count, flush=True)
    n = len(rows)
    names = sorted({r[3] for r in rows})
    data = dict(xy=np.array([r[0] for r in rows], np.float32), lat=np.array([r[1] for r in rows]),
                lon=np.array([r[2] for r in rows]), id=np.array([names.index(r[3]) for r in rows]),
                time=np.array([r[4] for r in rows], np.int64), wind=np.zeros((n, 36, 2), np.float32),
                wind_mask=np.zeros((n, 36), bool), wind_published=np.full((n, 36), -1, np.int64),
                ocean=np.zeros((n, 2, PATCH, PATCH), np.float32), ocean_mask=np.zeros(n, bool))
    v2.atomic_npz(OUT / "test.npz", **data)
    v2.atomic_json(OUT / "test.json", dict(source="OSMC_flattened", buoys=len(names), months=counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["wind", "ocean", "test"])
    parser.add_argument("split", nargs="?", choices=[*SIZES, "test"])
    args = parser.parse_args()
    if args.step == "test":
        test_windows()
    else:
        fresh = (wind if args.step == "wind" else ocean)(args.split)
        # Separate files, so that wind and ocean can be fetched at the same time.
        v2.atomic_npz(OUT / f"{args.split}-{args.step}.npz", **fresh)

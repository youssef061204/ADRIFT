import argparse
import datetime as dt
import hashlib
import json
import pathlib
import urllib.request
import urllib.error
import zipfile
import struct
import time

import h5py
import numpy as np
import polars as pl
import shapely
from shapely.affinity import translate
from pyproj import Geod

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SOURCE = "https://erddap.ldl.ucsd.edu/erddap/files/GDP_DMP_Position/"
LAND = "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip"
SPLITS = {"train": (2017, 2022, 60000), "val": (2023, 2023, 5000), "cal": (2024, 2024, 5000), "test": (2025, 2025, 5000)}
GEOD = Geod(ellps="WGS84")
VERSION = 1


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(url, temporary)
                temporary.replace(path)
                break
            except (OSError, urllib.error.URLError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    digest = sha(path)
    checksum = path.with_suffix(path.suffix + ".sha256")
    if checksum.exists() and checksum.read_text().strip() != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    temporary_checksum = checksum.with_suffix(".tmp")
    temporary_checksum.write_text(digest + "\n")
    temporary_checksum.replace(checksum)
    return digest


def month_file(year, month):
    return RAW / f"sensors-Dn_{year}{month:02}.nc"


def read_month(path, year, month):
    with h5py.File(path) as file:
        def field(*names):
            for name in names:
                if name in file:
                    return np.asarray(file[name]).ravel()
            raise ValueError(f"{path}: missing {names}")
        ids = field("wmo_ID", "wmo_id", "WMO_ID")
        seconds = field("time")
        lat = field("latitude", "lat")
        lon = field("longitude", "lon")
    total = len(ids)
    start = dt.datetime(year, month, 1, tzinfo=dt.timezone.utc).timestamp()
    end = dt.datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=dt.timezone.utc).timestamp()
    rounded = np.rint(seconds / 3600) * 3600
    valid = (
        np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids)) &
        np.isfinite(seconds) & (np.abs(rounded - seconds) < 1) &
        (rounded >= start) & (rounded < end) &
        np.isfinite(lat) & (np.abs(lat) <= 90) &
        np.isfinite(lon) & (np.abs(lon) <= 180)
    )
    frame = pl.DataFrame({"id": ids[valid].astype(np.int64), "time": rounded[valid].astype(np.int64),
                          "lat": lat[valid].astype(np.float32), "lon": ((lon[valid].astype(np.float64)+180)%360-180).astype(np.float32)})
    # Keep identical repeats once and discard every observation at an ambiguous timestamp.
    unique = frame.unique()
    dedup = unique.filter(pl.len().over(["id", "time"]) == 1).sort(["id", "time"])
    counts = {"raw": total, "invalid": total - len(frame), "identical_duplicates": len(frame)-len(unique),
              "conflicting_records": len(unique)-len(dedup), "validated": len(dedup)}
    return dedup, counts


def land_tree(path):
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(next(n for n in archive.namelist() if n.endswith(".shp")))
    parts = []
    offset = 100
    while offset < len(raw):
        _, words = struct.unpack_from(">2i", raw, offset)
        body = raw[offset+8:offset+8+words*2]
        offset += 8 + words*2
        kind = struct.unpack_from("<i", body)[0]
        if kind != 5:
            raise ValueError(f"Unexpected Natural Earth shape type {kind}")
        rings, points = struct.unpack_from("<2i", body, 36)
        starts = np.frombuffer(body, dtype="<i4", count=rings, offset=44)
        coordinates = np.frombuffer(body, dtype="<f8", count=points*2, offset=44+rings*4).reshape(-1,2)
        # Filling interior rings conservatively excludes inland waters.
        for start, end in zip(starts, np.r_[starts[1:], points]):
            polygon = shapely.Polygon(coordinates[start:end])
            if not polygon.is_valid:
                polygon = shapely.make_valid(polygon)
            parts.append(polygon)
    return shapely.STRtree([translate(g, xoff=offset) for g in parts for offset in (-360, 0, 360)])


def offshore(lat, lon, tree):
    points = shapely.points(lon, lat)
    idx = tree.nearest(points)
    distance_degrees = shapely.distance(points, tree.geometries[idx])
    # A conservative angular-distance bound within the 100 km neighborhood,
    # including antimeridian copies. Locations close to land are excluded.
    lower_bound = distance_degrees * 110 * np.cos(np.deg2rad(np.abs(lat)+2))
    return lower_bound > 100


def windows(frame, tree):
    ids, time, lat, lon = [frame[c].to_numpy() for c in ("id", "time", "lat", "lon")]
    _, _, step_m = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    contiguous = (ids[:-1] == ids[1:]) & (np.diff(time) == 3600) & (step_m <= 15000)
    bounds = np.r_[0, np.flatnonzero(~contiguous)+1, len(ids)]
    starts = np.concatenate([np.arange(a, b-83, 84) for a,b in zip(bounds[:-1], bounds[1:]) if b-a>=84]) if np.any(np.diff(bounds)>=84) else np.empty(0,dtype=np.int64)
    origins = starts+47
    keep = (np.abs(lat[origins]) <= 75)
    idx = starts[:,None] + np.arange(84)
    keep &= np.all(np.abs(lat[idx])<=75, axis=1)
    starts = starts[keep]
    origins = starts+47
    accepted = offshore(lat[origins], lon[origins], tree)
    starts = starts[accepted]
    origins = starts+47
    idx = starts[:,None]+np.arange(84)
    a_lon = np.broadcast_to(lon[origins,None],idx.shape).astype(np.float64)
    a_lat = np.broadcast_to(lat[origins,None],idx.shape).astype(np.float64)
    az, _, metres = GEOD.inv(a_lon,a_lat,lon[idx].astype(np.float64),lat[idx].astype(np.float64))
    radians=np.deg2rad(az)
    xy=np.stack([np.sin(radians)*metres/1000,np.cos(radians)*metres/1000],axis=-1).astype(np.float32)
    xy[:,47,:] = 0
    stats = {"gaps": int(np.sum((ids[:-1]==ids[1:]) & (np.diff(time)!=3600))),
             "jumps": int(np.sum((ids[:-1]==ids[1:]) & (np.diff(time)==3600) & (step_m>15000))),
             "candidate_windows": len(keep), "latitude_rejected": int(np.sum(~keep)),
             "offshore_rejected": int(np.sum(~accepted)), "accepted_windows": len(starts)}
    return {"xy":xy,"lat":lat[origins],"lon":lon[origins],"id":ids[origins],"time":time[origins]},stats


def validated_month(raw, digest, year, month, destination, prior=None):
    receipt = destination.with_suffix(".json")
    if receipt.exists():
        prior = json.loads(receipt.read_text())
    if (prior and destination.exists() and prior["sha256"] == digest
            and prior["parquet_sha256"] == sha(destination)):
        frame = pl.read_parquet(destination)
        record = prior
    else:
        # Parquet is a derived cache. Rebuild an invalid or incomplete cache
        # from the already checksum-verified source and replace atomically.
        frame, counts = read_month(raw, year, month)
        temporary = destination.with_suffix(".tmp")
        frame.write_parquet(temporary, compression="zstd")
        temporary.replace(destination)
        record = {"sha256": digest, "parquet_sha256": sha(destination),
                  "parquet": str(destination.relative_to(DATA)), **counts}
    temporary_receipt = receipt.with_suffix(".tmp")
    temporary_receipt.write_text(json.dumps(record, indent=2))
    temporary_receipt.replace(receipt)
    return frame, record


def run(split_names):
    DATA.mkdir(exist_ok=True)
    tree = land_tree(RAW / "land.zip") if (RAW / "land.zip").exists() else None
    land_hash = download(LAND, RAW / "land.zip")
    if tree is None:
        tree=land_tree(RAW / "land.zip")
    manifest_path=DATA / "manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {"version": VERSION, "source": SOURCE, "land_source": LAND, "splits": {}}
    manifest["land_sha256"]=land_hash
    manifest["qc"] = {"time": "nearest UTC hour within 1 second; source month required",
        "coordinates": "finite, latitude within [-90,90], longitude within [-180,180) after canonicalization",
        "duplicates": "collapse identical positions; discard all positions with conflicting ID/time",
        "maximum_hourly_step_km": 15, "window_hours": 84, "origin_index": 47,
        "window_max_abs_latitude": 75, "offshore_minimum_km": 100,
        "offshore_method": "conservative angular distance bound to Natural Earth 1:110m land",
        "split_selection_seed": 231, "coordinates_local": "WGS84 inverse geodesic east/north km"}
    parquet=DATA / f"validated-v{VERSION}"
    parquet.mkdir(exist_ok=True)
    for split in split_names:
        first,last,cap=SPLITS[split]
        lineage={}
        all_windows=[]
        year_stats={}
        for year in range(first,last+1):
            frames=[]
            for month in range(1,13):
                raw=month_file(year,month)
                digest=download(SOURCE+raw.name, raw)
                destination=parquet / (raw.stem+".parquet")
                prior=manifest.get("splits", {}).get(split, {}).get("months", {}).get(raw.name)
                frame, record=validated_month(raw,digest,year,month,destination,prior)
                lineage[raw.name]=record
                counts={key:record[key] for key in ("raw","invalid","identical_duplicates","conflicting_records","validated")}
                frames.append(frame)
                print(split,year,month,counts,flush=True)
            frame=pl.concat(frames).sort(["id","time"])
            result, stats=windows(frame,tree)
            all_windows.append(result)
            year_stats[str(year)]=stats
            print(split,year,stats,flush=True)
        combined={key:np.concatenate([w[key] for w in all_windows]) for key in all_windows[0]}
        n=len(combined["id"])
        rng=np.random.default_rng(231)
        indices=np.sort(rng.choice(n,size=min(n,cap),replace=False))
        path=DATA / f"{split}.npz"
        temporary=path.with_suffix(".tmp")
        with temporary.open("wb") as out:
            np.savez_compressed(out, **{key:value[indices] for key,value in combined.items()})
        temporary.replace(path)
        manifest["splits"][split]={"years":[first,last],"cap":cap,"n":len(indices),"available_windows":n,"sha256":sha(path),"months":lineage,"year_qc":year_stats}
        temp_manifest=manifest_path.with_suffix(".tmp")
        temp_manifest.write_text(json.dumps(manifest,indent=2))
        temp_manifest.replace(manifest_path)
        print("COMPLETE",split,n,len(indices),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--splits",nargs="+",choices=SPLITS,default=list(SPLITS))
    args=parser.parse_args()
    run(args.splits)

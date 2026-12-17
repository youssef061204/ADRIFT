"""ADRIFT v2 source-vintage features. Wind is sampled at the final known fix.

This deliberately avoids sampling weather at hidden future observations.
Missing wind is represented by a zero vector plus a false availability mask.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import email.utils
import hashlib
import json
from pathlib import Path
import time
import threading
import urllib.request

import h5py
import numpy as np
import polars as pl

import data_pipeline as v1

OUT = v1.DATA / "v2"
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
UTC = dt.timezone.utc
HOUR = 3600
DAY = 24 * HOUR
DECODE_LOCK = threading.Lock()
SPLITS = ("train", "val", "cal", "dev", "confirm", "extra")


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


def month_strings(start, stop):
    cur = dt.datetime.fromtimestamp(int(start), UTC).replace(day=1, hour=0, minute=0, second=0)
    while cur.timestamp() <= stop:
        yield cur.strftime("%Y%m")
        cur = (cur + dt.timedelta(days=32)).replace(day=1)


def raw_month(month):
    original = v1.RAW / f"sensors-Dn_{month}.nc"
    if original.exists():
        path = original
    else:
        path = OUT / "raw" / original.name
    digest = v1.download(v1.SOURCE + path.name, path)
    return path, digest


def concatenate(windows):
    return {key: np.concatenate([part[key] for part in windows]) for key in windows[0]}


def new_windows(split):
    tree = v1.land_tree(v1.RAW / "land.zip")
    month_names = ["202601", "202602", "202603"] if split == "confirm" else ["202604"]
    frames = []
    receipts = {}
    for month in month_names:
        path, digest = raw_month(month)
        frame, counts = v1.read_month(path, int(month[:4]), int(month[4:]))
        frames.append(frame)
        receipts[month] = {"sha256": digest, **counts}
    data, stats = v1.windows(pl.concat(frames).sort(["id", "time"]), tree)
    # A fixed population with one origin per WMO; no future values rank the rows.
    if split == "confirm":
        order = sorted(range(len(data["id"])), key=lambda i: hash_key(data["id"][i], data["time"][i]))
        _, indexes = np.unique(data["id"][order], return_index=True)
        chosen = np.array(order)[np.sort(indexes)]
        data = {k: x[chosen] for k, x in data.items()}
    return data, {"sources": receipts, "windows": stats}


def hash_key(identifier, origin):
    return hashlib.sha256(f"{identifier}:{origin}:adrift-v2".encode()).hexdigest()


def key(ids, times):
    return np.asarray(ids, dtype=np.int64) * 10_000_000 + np.asarray(times, dtype=np.int64) // HOUR


def strain_history(data):
    times = data["time"][:,None] - np.arange(47,-1,-1)[None,:] * HOUR
    keys = key(data["id"][:,None], times).reshape(-1)
    out = np.full(keys.size, np.nan, dtype=np.float32)
    months = month_strings(times.min(), times.max())
    receipts = {}
    times = times.reshape(-1)
    for month in months:
        p, digest = raw_month(month)
        receipts[month] = digest
        start = dt.datetime.strptime(month, "%Y%m").replace(tzinfo=UTC)
        stop = (start + dt.timedelta(days=32)).replace(day=1)
        selected = np.flatnonzero((times >= start.timestamp()) & (times < stop.timestamp()))
        if not len(selected):
            continue
        with h5py.File(p) as h:
            if "drogue" not in h:
                continue
            obs = key(h["wmo_ID"][:], np.rint(h["time"][:] / HOUR) * HOUR)
            strain = np.asarray(h["drogue"][:], dtype=np.float32).ravel()
        obs = obs.ravel()
        order = np.argsort(obs)
        sorted_keys = obs[order]
        loc = np.searchsorted(sorted_keys, keys[selected])
        candidate = np.minimum(loc, len(sorted_keys)-1)
        match = sorted_keys[candidate] == keys[selected]
        # Ambiguous records never become a definitive strain measurement.
        before = np.maximum(candidate-1,0)
        after = np.minimum(candidate+1,len(sorted_keys)-1)
        match &= ((candidate==0) | (sorted_keys[before]!=sorted_keys[candidate]))
        match &= ((candidate==len(sorted_keys)-1) | (sorted_keys[after]!=sorted_keys[candidate]))
        value = strain[order[candidate]]
        match &= np.isfinite(value) & (value >= 0)
        out[selected[match]] = value[match]
    return out.reshape(len(data["id"]),48), receipts


def bootstrap(split):
    path = OUT / f"{split}.npz"
    raw_source = v1.DATA / f"{'test' if split=='dev' else split}.npz"
    if split in ("confirm","extra"):
        data, meta = new_windows(split)
    else:
        with np.load(raw_source) as source:
            data = dict(source)
        meta = {"v1_split_sha256": v1.sha(raw_source)}
    data["strain"], receipts = strain_history(data)
    n = len(data["id"])
    data["wind"] = np.zeros((n,36,2),np.float32)
    data["wind_mask"] = np.zeros((n,36),bool)
    data["wind_issue"] = np.full(n,-1,np.int64)
    data["wind_published"] = np.full((n,36),-1,np.int64)
    atomic_npz(path,**data)
    atomic_json(OUT/f"{split}.json",{**meta,"strain_sources":receipts,"rows":n,
         "strain_valid_fraction":float(np.isfinite(data["strain"]).mean()),"sha256":v1.sha(path),
         "wind_count":0,"stage":"bootstrap","transformation_sha256":v1.sha(Path(__file__))})
    print("BOOTSTRAP",split,n,flush=True)


def cycle_for(origin):
    return (origin - 6*HOUR) // DAY * DAY


def get_url(cycle, lead):
    day = dt.datetime.fromtimestamp(int(cycle),UTC).strftime("%Y%m%d")
    return GFS + f"gfs.{day}/00/atmos/gfs.t00z.pgrb2.1p00.f{lead:03d}"


def ranges(index):
    lines=index.strip().splitlines()
    selected=[]
    for i,line in enumerate(lines[:-1]):
        if ":UGRD:10 m above ground:" in line or ":VGRD:10 m above ground:" in line:
            start=int(line.split(":")[1])
            end=int(lines[i+1].split(":")[1])-1
            selected.append((start,end))
    if len(selected)!=2 or selected[0][1]+1 != selected[1][0]:
        raise ValueError("Unexpected wind index layout")
    return selected


def decode(payload, offsets, cycle, lead):
    with DECODE_LOCK:
        return decode_serial(payload, offsets, cycle, lead)

def decode_serial(payload, offsets, cycle, lead):
    import eccodes
    grids={}
    base=offsets[0][0]
    for a,b in offsets:
        msg=payload[a-base:b-base+1]
        if msg[:4]!=b"GRIB" or msg[-4:]!=b"7777":
            raise ValueError("Invalid GRIB range")
        handle=eccodes.codes_new_from_message(msg)
        try:
            get=lambda name:eccodes.codes_get(handle,name)
            expected=dt.datetime.fromtimestamp(cycle,UTC).strftime("%Y%m%d")
            if str(get("dataDate"))!=expected or get("dataTime")!=0 or get("step")!=lead:
                raise ValueError("GRIB vintage mismatch")
            if (get("Ni"),get("Nj"),get("latitudeOfFirstGridPointInDegrees"),
                get("longitudeOfFirstGridPointInDegrees"),get("iScansNegatively"),
                get("jScansPositively"),get("jPointsAreConsecutive"))!=(360,181,90,0,0,0,0):
                raise ValueError("Unexpected geographic grid")
            grids[get("shortName")]=eccodes.codes_get_values(handle).reshape(181,360).astype(np.float32)
        finally:
            eccodes.codes_release(handle)
    return np.stack([grids["10u"],grids["10v"]])


def download_grid(cycle, lead):
    root=OUT/"gfs"
    root.mkdir(parents=True,exist_ok=True)
    stem=f"{cycle}_{lead}"
    path=root/(stem+".grib")
    receipt=root/(stem+".json")
    url=get_url(cycle,lead)
    if path.exists() and receipt.exists():
        meta=json.loads(receipt.read_text())
        if meta["sha256"]==v1.sha(path):
            return decode(path.read_bytes(),meta["ranges"],cycle,lead),meta
    offsets=ranges(urllib.request.urlopen(url+".idx",timeout=15).read().decode())
    start,end=offsets[0][0],offsets[-1][1]
    request=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
    with urllib.request.urlopen(request,timeout=20) as response:
        if response.status!=206 or not response.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise ValueError("Range not honored")
        payload=response.read(end-start+2)
        if len(payload)!=end-start+1:
            raise ValueError("Incomplete range")
        published=int(email.utils.parsedate_to_datetime(response.headers["Last-Modified"]).timestamp())
        meta={"url":url,"ranges":offsets,"published":published,"cycle":cycle,
              "lead":lead,"etag":response.headers.get("ETag"),"sha256":hashlib.sha256(payload).hexdigest()}
    values=decode(payload,offsets,cycle,lead)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    atomic_json(receipt,meta)
    return values,meta


def bilinear(grid, lat, lon):
    y=np.clip(90-np.asarray(lat),0,179.999999)
    x=np.asarray(lon)%360
    y0=np.floor(y).astype(int); x0=np.floor(x).astype(int)
    dy=y-y0; dx=x-x0
    x1=(x0+1)%360
    return (((1-dy)*(1-dx))*grid[:,y0,x0]+((1-dy)*dx)*grid[:,y0,x1]+
            (dy*(1-dx))*grid[:,y0+1,x0]+(dy*dx)*grid[:,y0+1,x1]).T


def select_cycles(data, split, days_per_month):
    cycles=np.unique(cycle_for(data["time"]))
    by_month={}
    for cycle in cycles:
        t=dt.datetime.fromtimestamp(int(cycle),UTC)
        if t < dt.datetime(2021,4,1,tzinfo=UTC):
            continue
        by_month.setdefault(t.strftime("%Y%m"),[]).append(int(cycle))
    chosen=[]
    for month, values in sorted(by_month.items()):
        values=sorted(values,key=lambda x:hash_key(month,x))
        chosen.extend(values[:days_per_month] if days_per_month else values)
    return sorted(chosen)


def wind_for_cycle(data, cycle):
    idx=np.flatnonzero(cycle_for(data["time"])==cycle)
    elapsed=(data["time"][idx]-cycle)//HOUR
    valid=elapsed[:,None]+np.arange(1,37)
    before=(valid//6)*6
    after=((valid+5)//6)*6
    leads=sorted(set(before.ravel())|set(after.ravel()))
    wind=np.zeros((len(idx),36,2),np.float32)
    mask=np.zeros((len(idx),36),bool)
    publication=np.full((len(idx),36),-1,np.int64)
    data_by_lead={}; failures={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(download_grid,int(cycle),int(l)):int(l) for l in leads}
        for future in concurrent.futures.as_completed(tasks):
            l=tasks[future]
            try:
                g,meta=future.result()
                data_by_lead[l]=(bilinear(g,data["lat"][idx],data["lon"][idx]),meta["published"])
            except Exception as exc:
                failures[l]=str(exc)
    for l in leads:
        for r in leads:
            active=(before==l)&(after==r)
            if not active.any() or l not in data_by_lead or r not in data_by_lead:
                continue
            left,p1=data_by_lead[l]; right,p2=data_by_lead[r]
            active &= (data["time"][idx]>=max(p1,p2))[:,None]
            frac=(valid-l)/max(r-l,1)
            interp=left[:,None,:]*(1-frac[...,None])+right[:,None,:]*frac[...,None]
            active &= np.isfinite(interp).all(-1)
            wind[active]=interp[active]
            mask[active]=True
            publication[active]=max(p1,p2)
    return idx,wind,mask,publication,failures


def enrich(split, days_per_month, workers):
    path=OUT/f"{split}.npz"
    with np.load(path) as npz:
        data=dict(npz)
    cycles=select_cycles(data,split,days_per_month)
    started=time.perf_counter()
    failures={}
    # Process isolated cycles with bounded download concurrency.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(wind_for_cycle,data,cycle):cycle for cycle in cycles}
        for i,future in enumerate(concurrent.futures.as_completed(tasks)):
            cycle=tasks[future]
            idx,w,m,p,failed=future.result()
            data["wind"][idx]=w
            data["wind_mask"][idx]=m
            data["wind_published"][idx]=p
            data["wind_issue"][idx]=np.where(m.any(axis=1),cycle,-1)
            if failed:
                failures[str(cycle)]=failed
            if i%5==0:
                print(split,i+1,len(cycles),int(data["wind_mask"].all(axis=1).sum()),flush=True)
    atomic_npz(path,**data)
    meta=json.loads((OUT/f"{split}.json").read_text())
    meta.update(stage="enriched",cycles=cycles,days_per_month=days_per_month,failures=failures,
        wind_count=int(data["wind_mask"].all(axis=1).sum()),
        wind_hour_count=int(data["wind_mask"].sum()),wind_units="m/s",sample="last known location",
        sha256=v1.sha(path),seconds=time.perf_counter()-started,
        transformation_sha256=v1.sha(Path(__file__)))
    atomic_json(OUT/f"{split}.json",meta)
    print("ENRICHED",split,meta["wind_count"],meta["seconds"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["bootstrap","wind","all"])
    parser.add_argument("--splits",nargs="+",choices=SPLITS,default=list(SPLITS))
    parser.add_argument("--days-per-month",type=int,default=3)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    for split in args.splits:
        if args.stage in ("bootstrap","all"):
            bootstrap(split)
        if args.stage in ("wind","all"):
            enrich(split,args.days_per_month,args.workers)


if __name__=="__main__":
    main()


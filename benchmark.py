"""Measure local research runtime on validation data using a reproducible baseline cloud."""
import ctypes
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import numpy as np
from fastapi.testclient import TestClient

import app as server
import data_pipeline
from search import Search

ROOT = Path(__file__).resolve().parent


def memory():
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel.GetCurrentProcess()
        if ctypes.WinDLL("psapi").GetProcessMemoryInfo(ctypes.c_void_p(process),
                ctypes.byref(counters), counters.cb):
            return {"rss_mib": counters.rss / 2**20, "peak_rss_mib": counters.peak_rss / 2**20}
        raise OSError("Unable to read process memory counters")
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_mib": peak / (2**20 if sys.platform == "darwin" else 1024)}


def stats(values):
    return {"n": len(values), "median_ms": float(np.median(values)*1000),
            "p95_ms": float(np.percentile(values,95)*1000), "max_ms": max(values)*1000}


def baseline(history, lat, lon, time, model, particles, seed):
    # Reproducible extrapolation of recent observed velocity with a persistent
    # particle velocity perturbation and hourly noise.
    rng = np.random.default_rng(seed)
    recent = np.diff(history[-7:],axis=0).mean(0)
    bias = rng.normal(0, .25, (particles,1,2))
    noise = rng.normal(0,.15,(particles,36,2))
    return np.cumsum(recent + bias + noise,axis=1).astype(np.float32)


def search_benchmark(data):
    report = {}
    for n in (512,4096):
        proposals, updates, missions = [], [], []
        for i in range(8):
            cloud = baseline(data["xy"][i,:48],0,0,0,"velocity",n,7291+i)
            search = Search(cloud)
            started_mission = perf_counter()
            for _ in range(12):
                started = perf_counter()
                point = search.propose()[0][0]
                proposals.append(perf_counter()-started)
                started = perf_counter()
                search.advance(point)
                updates.append(perf_counter()-started)
            missions.append(perf_counter()-started_mission)
        report[str(n)] = {"propose": stats(proposals), "advance": stats(updates),
                          "complete_mission": stats(missions), "memory": memory()}
    return report


def query_benchmark():
    # Aggregate actual latitude and longitude values for the full validation
    # partition. A count alone could be answered from Parquet metadata.
    glob = str(ROOT / "data" / "validated-v1" / "sensors-Dn_2023*.parquet")
    sql = "SELECT count(*), count(DISTINCT id), avg(abs(lat)), avg(abs(lon)) FROM read_parquet(?)"
    times = []
    with duckdb.connect() as db:
        for _ in range(4):
            start = perf_counter()
            row = db.execute(sql,[glob]).fetchone()
            times.append(perf_counter()-start)
    return {"rows": row[0], "distinct_ids": row[1], "mean_abs_lat": row[2],
            "mean_abs_lon": row[3], "elapsed": stats(times),
            "median_rows_per_second": row[0]/float(np.median(times)),
            "query": sql, "memory": memory()}


def api_benchmark(data):
    results={}
    server.cases.cache_clear()
    try:
        with tempfile.TemporaryDirectory() as name:
            with patch.object(server,"runtime",Path(name)), patch.object(server,"catalog",lambda:data), \
                    patch.dict(sys.modules,{"forecast":SimpleNamespace(predict=baseline)}):
                states=[]
                for n in (512,4096):
                    updates=[]
                    with TestClient(server.app) as http:
                        start=perf_counter()
                        response=http.post("/api/v1/missions",json={"scenario":"0","particles":n})
                        response.raise_for_status()
                        create=perf_counter()-start
                        state=response.json()
                        url=f"/api/v1/missions/{state['id']}"
                        start=perf_counter()
                        raw=http.get(url+"/particles")
                        raw.raise_for_status()
                        particle_ms=(perf_counter()-start)*1000
                        for step in range(4):
                            start=perf_counter()
                            response=http.post(url+"/actions",json={"action":"step","step":step})
                            response.raise_for_status()
                            updates.append(perf_counter()-start)
                            state=response.json()
                        assert http.post(url+"/actions",json={"action":"step","step":0}).status_code==409
                        assert http.post(url+"/actions",json={"action":"step","step":4,"point":[1e6,1e6]}).status_code==422
                        assert http.get(url).json()==state
                    # Reconnect with a new client; state and events must be persisted.
                    with TestClient(server.app) as http:
                        start=perf_counter()
                        restored=http.get(url).json()
                        restore_ms=(perf_counter()-start)*1000
                        assert restored==state and restored["truth"] is None
                        start=perf_counter()
                        with http.websocket_connect(url+"/events?after=1") as ws:
                            events=[ws.receive_json() for _ in range(3)]
                        replay_ms=(perf_counter()-start)*1000
                        assert [event["seq"] for event in events]==[2,3,4]
                    results[str(n)]={"create_ms":create*1000,"action":stats(updates),
                        "particles_ms":particle_ms,"particle_bytes":len(raw.content),
                        "reconnect_state_ms":restore_ms,"replay_three_events_ms":replay_ms,
                        "stale_and_invalid_action_rejected":True,"persisted_state_equal":True}
                    states.append(state)
                results["sqlite_bytes"]=(Path(name)/"lab.db").stat().st_size
    finally:
        server.cases.cache_clear()
    return results


def recovery_benchmark():
    with tempfile.TemporaryDirectory() as name:
        path=Path(name)/"source.nc"
        path.write_bytes(b"first")
        expected=data_pipeline.download("unused",path)
        assert data_pipeline.download("unused",path)==expected
        path.write_bytes(b"corrupted")
        try:
            data_pipeline.download("unused",path)
        except ValueError:
            corrupted=True
        else:
            corrupted=False
        target=Path(name)/"incomplete.nc"
        def broken(url, temporary):
            Path(temporary).write_bytes(b"incomplete")
            raise OSError("simulated interrupted transfer")
        with patch.object(data_pipeline.urllib.request,"urlretrieve",broken), patch.object(data_pipeline.time,"sleep"):
            try:
                data_pipeline.download("unused",target)
            except OSError:
                interrupted=not target.exists() and target.with_suffix(".nc.part").exists()
            else:
                interrupted=False
        def retry(url, temporary):
            Path(temporary).write_bytes(b"completed")
        with patch.object(data_pipeline.urllib.request,"urlretrieve",retry):
            assert data_pipeline.download("unused",target)==data_pipeline.sha(target)
        recovered=target.read_bytes()==b"completed" and not target.with_suffix(".nc.part").exists()
        assert corrupted and interrupted and recovered
    return {"checksum_mismatch_rejected":corrupted,"failed_download_not_promoted":interrupted,
            "retry_completed_atomically":recovered}


def main():
    with np.load(ROOT/"data"/"val.npz") as source:
        data={k:source[k][:16] for k in source}
    result={"platform":platform.platform(),"python":platform.python_version(),
            "logical_cpu_count":os.cpu_count(),"case_source":"validation 2023; first 16 selected windows",
            "cloud_source":"baseline recent velocity plus seeded persistent velocity and hourly noise, no learned model",
            "search":search_benchmark(data),"duckdb":query_benchmark(),
            "api":api_benchmark(data),"recovery":recovery_benchmark(),"memory":memory()}
    path=ROOT/"artifacts"/"performance.json"
    path.parent.mkdir(exist_ok=True)
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(path)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

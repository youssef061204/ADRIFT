
"""Measure the real local HTTP API after starting ADRIFT on port 8765."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.request
import numpy as np

BASE="http://127.0.0.1:8765/api/v2"


def request(path,body=None):
    data=json.dumps(body).encode() if body is not None else None
    started=time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(BASE+path,data,{"Content-Type":"application/json"}),timeout=60) as r:
        result=json.load(r)
    return result,1000*(time.perf_counter()-started)


def mission(case,policy):
    state,create=request("/missions",dict(scenario=case["id"],budget=96,policy=policy))
    times=[]
    for i in range(12):
        body={"step":i}
        if state["decision"] and state["decision"]["action"]=="query":
            body["answer"]=1
        state,ms=request("/missions/"+state["id"]+"/actions",body)
        times.append(ms)
    assert state["snapshot"]["step"]==12
    return create,times


def stats(xs):
    return {"n":len(xs),"p50_ms":float(np.median(xs)),"p95_ms":float(np.percentile(xs,95)),"max_ms":float(max(xs))}


def main():
    cases,_=request("/scenarios")
    serial=[mission(case,"no_query") for case in cases[:4]]
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel=list(pool.map(lambda case:mission(case,"fixed"),cases[4:8]))
    elapsed=time.perf_counter()-started
    out={"scope":"Live local HTTP API, 4,096 real model particles per mission, browser-independent; 4 serial no-query missions plus 4 concurrently processed fixed-query missions",
         "serial_create":stats([x[0] for x in serial]),"serial_actions":stats([t for x in serial for t in x[1]]),
         "concurrent_actions":stats([t for x in parallel for t in x[1]]),"concurrent_missions":4,
         "concurrent_elapsed_seconds":elapsed,"actions_per_second":48/elapsed}
    Path("artifacts/v2/api-performance.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()

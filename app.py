"""Local research server. Archived futures stay in the scorer until reveal."""
import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import uuid
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request as HTTPRequest
from starlette.middleware.trustedhost import TrustedHostMiddleware

from search import STRATEGIES, Search, detection, ensemble

app = FastAPI(title="ADRIFT", version="2.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver","[::1]"])
BASE = "/api/v1"
runtime = Path(os.getenv("ADRIFT_RUNTIME","runtime"))
runtime.mkdir(exist_ok=True)
log = logging.getLogger("uvicorn.error")


def local_origin(request):
    origin = request.headers.get("origin")
    scheme = "https" if request.scope["scheme"] in ("https", "wss") else "http"
    host = request.headers.get("host")
    return origin is None or origin == f"{scheme}://{host}" or (
        host in ("127.0.0.1:8765", "localhost:8765") and
        origin in ("http://127.0.0.1:5173", "http://localhost:5173")
    )


@app.middleware("http")
async def check_origin(request: HTTPRequest, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS") and not local_origin(request):
        return Response(status_code=403)
    return await call_next(request)


def database():
    db = sqlite3.connect(runtime/"lab.db", timeout=15)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS missions (id TEXT PRIMARY KEY, state TEXT, cloud BLOB, truth BLOB);
        CREATE TABLE IF NOT EXISTS events (id TEXT, seq INTEGER, payload TEXT, PRIMARY KEY(id,seq));
    """)
    return db


@lru_cache
def catalog():
    source = Path("data/test.npz")
    if not source.exists():
        source = Path("artifacts/scenarios.npz")
    if not source.exists():
        raise HTTPException(503,"Run data_pipeline.py to prepare scenarios")
    with np.load(source) as data:
        return {k:data[k][:500] for k in ("xy","lat","lon","id","time")}


@lru_cache
def cases():
    from pyproj import Geod
    geo = Geod(ellps="WGS84")
    records = []
    data = catalog()
    for i, series in enumerate(data["xy"]):
        lat,lon = float(data["lat"][i]),float(data["lon"][i])
        x,y = series[:48].T
        lons,lats,_ = geo.fwd(np.full(48,lon),np.full(48,lat),np.degrees(np.arctan2(x,y)),np.hypot(x,y)*1000)
        records.append(dict(id=str(i), wmo=int(data["id"][i]), time=int(data["time"][i]),lat=lat,lon=lon,track=np.column_stack((lons,lats)).tolist()))
    return records


@app.get(BASE+"/scenarios")
def scenarios():
    return cases()


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid",allow_inf_nan=False)


class Create(Request):
    scenario: str = Field(pattern=r"^[0-9]{1,3}$")
    strategy: str = "coherent"
    model: Literal["physics","damped","stationary","boosted","velocity","tcn"]="physics"
    seed: int = Field(default=7291,ge=0,le=2**31-1)
    particles: int = Field(default=4096,ge=32,le=4096)


class Action(Request):
    action: Literal["step","reveal"]
    step: int = Field(ge=0,le=12)
    point: tuple[float,float]|None = None


class Fork(Request):
    step: int = Field(ge=0,le=12)
    strategy: str|None = None


def get_row(db,key,fields="state"):
    row=db.execute(f"SELECT {fields} FROM missions WHERE id=?", (key,)).fetchone()
    if row is None:
        raise HTTPException(404,"Unknown mission")
    return row


def unpack(blob):
    return np.frombuffer(blob,dtype="<f4").reshape(-1,36,2)


def compute(config,paths,truth,route,reveal=False):
    search=Search(ensemble(paths,config["strategy"],config["seed"]+1), config["strategy"])
    for point in route[1:]:
        search.advance(point)
    reveal = reveal or len(route)==13
    return dict(**config,history=catalog()["xy"][int(config["scenario"]),:48].tolist(),
        step=len(route)-1,route=route,weights=search.weights.tolist(),
        candidates=[] if reveal else [dict(point=p.tolist(),gain=g) for p,g in search.propose()],
        expected=1-search.survival,truth=truth.tolist() if reveal else None,
        score=detection(truth,route) if reveal else None)


def persist(db,state,event,paths=None,truth=None):
    key=state["id"]
    data=json.dumps(state,allow_nan=False)
    if paths is None:
        db.execute("UPDATE missions SET state=? WHERE id=?",(data,key))
    else:
        db.execute("INSERT INTO missions VALUES(?,?,?,?)",(key,data,paths.astype("<f4").tobytes(),truth.astype("<f4").tobytes()))
    db.execute("INSERT INTO events SELECT ?,coalesce(max(seq),-1)+1,? FROM events WHERE id=?",(key,json.dumps(event),key))
    db.commit()
    log.info(json.dumps(dict(mission=key,step=state["step"],event=event["action"])))
    return state


def check_strategy(strategy):
    if strategy not in STRATEGIES:
        raise HTTPException(422,"Unknown strategy")


@app.post(BASE+"/missions")
def create(request:Create):
    check_strategy(request.strategy)
    i=int(request.scenario)
    if i>=len(cases()):
        raise HTTPException(404,"Unknown scenario")
    from forecast import predict
    import torch
    torch.set_num_threads(2)
    case=cases()[i]
    xy=catalog()["xy"][i]
    paths=predict(xy[:48].copy(),case["lat"],case["lon"],case["time"],request.model,request.particles,request.seed)
    config=dict(**request.model_dump(),id=uuid.uuid4().hex)
    state=compute(config,paths,xy[48:],[[0.,0.]])
    with closing(database()) as db:
        return persist(db,state,dict(action="create",**config),paths,xy[48:])


@app.get(BASE+"/missions/{key}")
def read(key:str):
    with closing(database()) as db:
        return json.loads(get_row(db,key)[0])


@app.get(BASE+"/missions/{key}/particles")
def particles(key:str):
    with closing(database()) as db:
        state,cloud=get_row(db,key,"state,cloud")
    cfg=json.loads(state)
    paths=ensemble(unpack(cloud),cfg["strategy"],cfg["seed"]+1)
    return Response(paths.tobytes(),media_type="application/octet-stream")


def restore(db,key):
    payload,cloud,truth=get_row(db,key,"state,cloud,truth")
    state=json.loads(payload)
    config={k:state[k] for k in ("id","scenario","strategy","model","particles","seed")}
    return state,config,unpack(cloud),unpack(truth)[0]


@app.post(BASE+"/missions/{key}/actions")
def action(key:str,request:Action):
    with closing(database()) as db:
        db.execute("BEGIN IMMEDIATE")
        state,config,paths,truth=restore(db,key)
        if state["step"]!=request.step or state["truth"] is not None:
            raise HTTPException(409,"Mission changed or closed. Reload before advancing.")
        route=state["route"]
        if request.action=="step":
            route.append(request.point or state["candidates"][0]["point"])
        try:
            updated=compute(config,paths,truth,route,request.action=="reveal")
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        return persist(db,updated,request.model_dump())


@app.post(BASE+"/missions/{key}/fork")
def fork(key:str,request:Fork):
    with closing(database()) as db:
        state,config,paths,truth=restore(db,key)
        if request.step>state["step"]:
            raise HTTPException(422,"Choose an existing step")
        config.update(id=uuid.uuid4().hex,strategy=request.strategy or config["strategy"])
        check_strategy(config["strategy"])
        updated=compute(config,paths,truth,state["route"][:request.step+1])
        return persist(db,updated,dict(action="fork",parent=key,step=request.step),paths,truth)


@app.websocket(BASE+"/missions/{key}/events")
async def events(ws:WebSocket,key:str,after:int=-1):
    if not local_origin(ws):
        return await ws.close(1008)
    await ws.accept()
    try:
        with closing(database()) as db:
            if not db.execute("SELECT 1 FROM missions WHERE id=?",(key,)).fetchone():
                return await ws.close(1008)
            while True:
                for seq,payload in db.execute("SELECT seq,payload FROM events WHERE id=? AND seq>? ORDER BY seq",(key,after)).fetchall():
                    await ws.send_json(dict(seq=seq,**json.loads(payload)))
                    after=seq
                try:
                    if (await asyncio.wait_for(ws.receive(),.25))["type"]=="websocket.disconnect":
                        break
                except asyncio.TimeoutError:
                    pass
    except WebSocketDisconnect:
        pass


@app.get(BASE+"/experiments")
def experiments():
    report=Path("artifacts/results.json")
    if not report.exists():
        return dict(count=0,models=[],strategies=[])
    result = json.loads(report.read_text())
    matched = Path("artifacts/runs") / result["run"] / "matched-distance/results.json"
    if matched.exists():
        result["matchedDistance"] = json.loads(matched.read_text())
    return result


class Job(Request):
    task: Literal["ingest","train","evaluate"]


job_lock=threading.Lock()
jobs={}


@app.post(BASE+"/jobs",status_code=202)
def schedule(request:Job):
    if os.getenv("ADRIFT_JOBS")!="1":
        raise HTTPException(403,"Set ADRIFT_JOBS=1 on a local research server")
    with job_lock:
        if any(p.poll() is None for p in jobs.values()):
            raise HTTPException(409,"A research job is running")
        key=uuid.uuid4().hex
        script={"ingest":"data_pipeline.py","train":"train.py","evaluate":"evaluate.py"}[request.task]
        with (runtime/f"{key}.log").open("wb") as output:
            jobs[key]=subprocess.Popen([sys.executable,"-u",script],stdout=output,stderr=subprocess.STDOUT)
        return dict(id=key)


@app.get(BASE+"/jobs/{key}")
def status(key:str):
    if key not in jobs:
        raise HTTPException(404,"Unknown job")
    return dict(id=key,exit_code=jobs[key].poll())


from adrift.api import router as research_router
app.include_router(research_router)

if Path("web/dist").exists():
    app.mount("/",StaticFiles(directory="web/dist",html=True))

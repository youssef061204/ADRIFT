
"""Local mission research API with transactional replay and branch operations."""
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from .planning import Config, Planner

ROOT=Path(__file__).resolve().parent.parent
BUNDLES=ROOT/"web/public/bundles"
DATABASE=ROOT/"runtime/v2-missions.sqlite"
router=APIRouter(prefix="/api/v2")


def db():
    DATABASE.parent.mkdir(exist_ok=True)
    con=sqlite3.connect(DATABASE,timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS missions(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    return con


@lru_cache(maxsize=12)
def load_case(case_id):
    catalog=json.loads((BUNDLES/"catalog.json").read_text())
    choice=next((r for r in catalog if r["id"]==case_id),None)
    if choice is None:raise HTTPException(404,"Unknown scenario")
    case=json.loads((BUNDLES/choice["file"]).read_text())
    raw=(BUNDLES/case["pathsFile"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=case["sha256"]:raise HTTPException(503,"Forecast checksum mismatch")
    paths=np.frombuffer(raw,dtype="<f4").reshape(case["particles"],36,2)
    return case,paths


class Create(BaseModel):
    scenario:str
    policy:str="adaptive"
    representation:str="coherent"
    budget:int=Field(default=96,ge=0,le=96)


class Action(BaseModel):
    step:int=Field(ge=0,le=12)
    answer:int|None=Field(default=None,ge=0,le=1)
    reveal:bool=False


class Fork(BaseModel):
    step:int=Field(ge=0,le=12)
    answer:int|None=Field(default=None,ge=0,le=1)


def load_row(con,key):
    row=con.execute("SELECT payload FROM missions WHERE id=?",(key,)).fetchone()
    if row is None:raise HTTPException(404,"Unknown mission")
    return json.loads(row[0])


def planner_from(row):
    case,paths=load_case(row["scenario"])
    if case["sha256"]!=row["forecast_sha256"]:raise HTTPException(409,"Forecast release changed")
    p=Planner(paths,row["policy"],row["representation"],Config(budget=row["budget"]),case["seed"])
    for event in row["events"]:
        decision=None if event["action"]=="idle" else event
        p.apply(decision,event.get("answer"))
    return p,case


def public(row,p=None,case=None):
    if p is None:p,case=planner_from(row)
    decision=row.get("decision") if "decision" in row else p.decide()
    return dict(id=row["id"],scenario=row["scenario"],policy=row["policy"],
                representation=row["representation"],budget=row["budget"],
                snapshot=p.snapshot(),decision=None if row["revealed"] else decision,
                truth=case["truth"] if row["revealed"] else None,forecast_sha256=row["forecast_sha256"])


def persist(con,row):
    con.execute("INSERT OR REPLACE INTO missions VALUES (?,?)",(row["id"],json.dumps(row,allow_nan=False)))


@router.get("/scenarios")
def scenarios():
    return json.loads((BUNDLES/"catalog.json").read_text())


@router.post("/missions")
def create(request:Create):
    case,paths=load_case(request.scenario)
    try:p=Planner(paths,request.policy,request.representation,Config(budget=request.budget),case["seed"])
    except ValueError as error:raise HTTPException(422,str(error)) from error
    row=dict(**request.model_dump(),id=uuid.uuid4().hex,forecast_sha256=case["sha256"],events=[],revealed=False,decision=p.decide())
    with closing(db()) as con:
        with con:persist(con,row)
    return public(row,p,case)


@router.get("/missions/{key}")
def state(key:str):
    with closing(db()) as con:return public(load_row(con,key))


@router.post("/missions/{key}/actions")
def advance(key:str,action:Action):
    # Compute outside the database write lock, then compare-and-swap the
    # immutable payload. Competing requests cannot advance the same version.
    with closing(db()) as con:
        previous=con.execute("SELECT payload FROM missions WHERE id=?",(key,)).fetchone()
        if previous is None:raise HTTPException(404,"Unknown mission")
        payload=previous[0]
        row=json.loads(payload)
        p,case=planner_from(row)
        if p.step!=action.step or row["revealed"]:raise HTTPException(409,"Stale or revealed mission")
        if action.reveal:row["revealed"]=True
        else:
            decision=row["decision"] if "decision" in row else p.decide()
            try:p.apply(decision,action.answer)
            except ValueError as error:raise HTTPException(422,str(error)) from error
            row["events"]=p.events
        row["decision"]=None if row["revealed"] else p.decide()
        with con:
            changed=con.execute("UPDATE missions SET payload=? WHERE id=? AND payload=?",
                                (json.dumps(row,allow_nan=False),key,payload)).rowcount
            if not changed:raise HTTPException(409,"Mission changed concurrently")
    return public(row,p,case)


@router.post("/missions/{key}/fork")
def fork(key:str,request:Fork):
    with closing(db()) as con:
        with con:
            con.execute("BEGIN IMMEDIATE")
            row=load_row(con,key)
            if request.step>len(row["events"]):raise HTTPException(422,"Cannot fork future step")
            row=dict(row,id=uuid.uuid4().hex,events=row["events"][:request.step],revealed=False)
            p,case=planner_from(row)
            if request.answer is not None:
                decision=p.decide()
                if not decision or decision["action"]!="query":raise HTTPException(422,"No query at selected step")
                p.apply(decision,request.answer);row["events"]=p.events
            row["decision"]=p.decide()
            persist(con,row)
    return public(row,p,case)

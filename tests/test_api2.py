
import json
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from fastapi.testclient import TestClient
import adrift.api as api


def test_versioned_replay_and_fork(monkeypatch,tmp_path):
    monkeypatch.setattr(api,"DATABASE",tmp_path/"mission.sqlite")
    app=FastAPI()
    app.include_router(api.router)
    client=TestClient(app)
    scenario=client.get("/api/v2/scenarios").json()[0]["id"]
    create=client.post("/api/v2/missions",json={"scenario":scenario,"policy":"fixed","budget":72})
    assert create.status_code==200
    root=create.json()
    url="/api/v2/missions/"+root["id"]
    assert root["truth"] is None
    for step in range(4):
        response=client.post(url+"/actions",json={"step":step})
        assert response.status_code==200,response.text
    current=client.get(url).json()
    assert current["decision"]["action"]=="query"
    branches=[client.post(url+"/fork",json={"step":4,"answer":a}).json() for a in (0,1)]
    assert branches[0]["snapshot"]["weights"]!=branches[1]["snapshot"]["weights"]
    assert client.get(url).json()==current
    assert client.post(url+"/actions",json={"step":3}).status_code==409
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes=list(pool.map(lambda _:client.post(url+"/actions",json={"step":4,"answer":1}).status_code,range(2)))
    assert sorted(outcomes)==[200,409]
    snap=client.get(url).json()
    assert snap["snapshot"]["step"]==5
    assert client.post(url+"/actions",json={"step":5,"reveal":True}).json()["truth"] is not None

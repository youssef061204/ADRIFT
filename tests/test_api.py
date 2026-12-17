import numpy as np
import pytest
from fastapi.testclient import TestClient
import app as server
import sys
from types import SimpleNamespace


@pytest.fixture
def client(tmp_path, monkeypatch):
    xy = np.zeros((2, 84, 2), dtype=np.float32)
    xy[:, :, 0] = np.arange(84) - 47
    xy[1, 48:, 1] = 123
    data = dict(xy=xy, lat=np.array([10., -10.]), lon=np.array([150., -150.]),
                id=np.array([10, 20]), time=np.array([1735689600, 1735776000]))
    monkeypatch.setattr(server, "catalog", lambda: data)
    monkeypatch.setattr(server, "runtime", tmp_path)
    monkeypatch.setattr(server, "jobs", {})
    server.cases.cache_clear()

    def predict(history, lat, lon, time, model, particles, seed):
        rng = np.random.default_rng(seed)
        return rng.normal(0, 1, (particles, 36, 2)).astype(np.float32)

    monkeypatch.setitem(sys.modules, "forecast", SimpleNamespace(predict=predict))
    with TestClient(server.app) as test:
        yield test, data
    server.cases.cache_clear()


def test_mission_lifecycle(client):
    http, data = client
    scenarios = http.get("/api/v1/scenarios").json()
    assert len(scenarios) == 2
    assert len(scenarios[0]["track"]) == 48
    assert not {"truth", "future", "xy"} & scenarios[0].keys()
    create = http.post("/api/v1/missions", json={"scenario": "1", "particles": 32})
    assert create.status_code == 200
    state = create.json()
    key = state["id"]
    url = f"/api/v1/missions/{key}"
    assert state["truth"] is None and state["score"] is None
    assert state["history"] == data["xy"][1, :48].tolist()
    assert http.get(url).json() == state
    paths = np.frombuffer(http.get(url + "/particles").content, dtype=np.float32)
    assert paths.shape == (32*36*2,)
    assert np.max(np.abs(paths)) < 10
    assert http.post(url + "/actions", json={"action": "step", "step": 0, "point": [500, 0]}).status_code == 422
    updated = http.post(url + "/actions", json={"action": "step", "step": 0}).json()
    assert updated["step"] == 1 and updated["truth"] is None
    assert http.post(url + "/actions", json={"action": "step", "step": 0}).status_code == 409
    branch = http.post(url + "/fork", json={"step": 0, "strategy": "greedy"}).json()
    assert branch["id"] != key and branch["step"] == 0 and branch["truth"] is None
    assert http.post(url + "/fork", json={"step": 3}).status_code == 422
    with http.websocket_connect(url + "/events") as ws:
        assert ws.receive_json()["action"] == "create"
        event = ws.receive_json()
        assert event["action"] == "step" and event["seq"] == 1
    with http.websocket_connect(url + "/events?after=0") as ws:
        assert ws.receive_json()["seq"] == 1
    revealed = http.post(url + "/actions", json={"action": "reveal", "step": 1}).json()
    assert revealed["truth"] == data["xy"][1, 48:].tolist()
    assert revealed["score"] is not None and revealed["candidates"] == []
    assert http.post(url + "/actions", json={"action": "step", "step": 1}).status_code == 409
    assert http.get(f"/api/v1/missions/{branch['id']}").json()["truth"] is None


def test_validation_and_jobs(client, monkeypatch):
    http, _ = client
    assert http.get("/api/v1/missions/missing").status_code == 404
    assert http.get("/api/v1/missions/missing/particles").status_code == 404
    assert http.post("/api/v1/missions", json={"scenario": "9"}).status_code == 404
    assert http.post("/api/v1/missions", json={"scenario": "0", "strategy": "wrong"}).status_code == 422
    assert http.post("/api/v1/missions", json={"scenario": "0", "particles": 1}).status_code == 422
    assert http.get("/api/v1/experiments").status_code == 200
    monkeypatch.delenv("ADRIFT_JOBS", raising=False)
    assert http.post("/api/v1/jobs", json={"task": "train"}).status_code == 403
    assert http.get("/api/v1/jobs/missing").status_code == 404

    class Process:
        def poll(self):
            return None

    monkeypatch.setenv("ADRIFT_JOBS", "1")
    monkeypatch.setattr(server.subprocess, "Popen", lambda *args, **kwargs: Process())
    response = http.post("/api/v1/jobs", json={"task": "train"})
    assert response.status_code == 202
    key = response.json()["id"]
    assert http.get(f"/api/v1/jobs/{key}").json()["exit_code"] is None
    assert http.post("/api/v1/jobs", json={"task": "evaluate"}).status_code == 409


def test_browser_origin_on_mutations_and_events(client):
    from starlette.websockets import WebSocketDisconnect
    http, _ = client
    path = "/api/v2/missions"
    assert http.post(path, json={}, headers={"Origin": "http://testserver"}).status_code == 422
    for origin in ("null", "https://example.org", "http://testserver.example.org"):
        assert http.post(path, json={}, headers={"Origin": origin}).status_code == 403
        with pytest.raises(WebSocketDisconnect) as closed:
            with http.websocket_connect("/api/v1/missions/example/events", headers={"Origin": origin}):
                pytest.fail("Cross-origin connection accepted")
        assert closed.value.code == 1008

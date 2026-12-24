import json
import urllib.error

import numpy as np
import pytest

from adrift import live

NOW = live.seconds("2026-12-24T10:00:00Z")
HEADER = "platform_code,time,latitude,longitude\n,UTC,degrees_north,degrees_east\n"


def feed(start, hours, buoy="b1", lat=30.0, lon=-40.0, speed=0.01, skip=()):
    rows = [f"{buoy},{live.iso(start + h * 3600)},{lat},{lon + speed * h}" for h in range(hours) if h not in skip]
    return (HEADER + "\n".join(rows) + "\n").encode()


@pytest.fixture
def log(tmp_path, monkeypatch):
    def straight(xy, lat, lon, at):
        velocity = np.array([track[-1] - track[-2] for track in xy])
        steps = np.arange(1, 37)[None, :, None]
        return velocity[:, None] * steps, np.ones((len(xy), 36, 2)) * steps, velocity
    monkeypatch.setattr(live, "predict", straight)
    return tmp_path


def test_parse_drops_conflicts_and_off_hour_fixes():
    raw = HEADER + "a,2026-12-24T01:00:00Z,10,190\na,2026-12-24T02:00:00Z,10,20\na,2026-12-24T02:00:00Z,11,20\na,2026-12-24T03:20:00Z,10,20\n"
    tracks = live.parse(raw.encode())
    assert list(tracks["a"].values()) == [(10.0, -170.0)]


def test_history_needs_recent_complete_plausible_tracks():
    track = live.parse(feed(NOW - 60 * 3600, 58))["b1"]
    (last, _, xy, filled), reason = live.history(track, NOW)
    assert reason is None and filled == 0 and xy.shape == (48, 2) and np.allclose(xy[-1], 0)
    assert last * 3600 <= NOW
    assert live.history(track, NOW + 9 * 3600)[1] == "no recent fix"
    assert live.history(live.parse(feed(NOW - 60 * 3600, 58, skip=range(20, 30)))["b1"], NOW)[1] == "incomplete history"
    jump = dict(track)
    jump[last - 5] = (31.0, -40.0)
    assert live.history(jump, NOW)[1] == "implausible jump"


def test_history_ignores_fixes_after_now():
    track = live.parse(feed(NOW - 60 * 3600, 100))["b1"]
    assert live.history(track, NOW)[0][0] * 3600 == NOW


def test_issue_then_score_uses_only_hours_after_publication(log):
    live.issue(log, NOW, feed(NOW - 60 * 3600, 58))
    forecast = json.loads((log / "forecasts/2026-12-24.json").read_bytes())
    assert live.issue(log, NOW, b"") is None
    calls = []

    def fetcher(start, stop):
        calls.append((start, stop))
        return "feed", feed(NOW - 60 * 3600, 110)
    live.score(log, NOW + 59 * 3600, fetcher)
    assert not calls
    live.score(log, NOW + 60 * 3600, fetcher)
    buoy = json.loads((log / "scores/2026-12-24.json").read_bytes())["buoys"][0]
    origin = live.seconds(forecast["buoys"][0]["origin"])
    assert all(origin + k * 3600 > live.seconds(forecast["scored_after"]) for k, _, _ in buoy["truth"])
    assert buoy["last_hour"] == 36 and buoy["velocity"]["ade"] < 0.1 and buoy["tcn"]["covered"] == buoy["hours"]
    summary = live.summarize(log, NOW + 72 * 3600)
    assert [d["status"] for d in summary["days"]] == ["scored", "missed", "missed", "due"]
    assert summary["missed"] == 2 and live.verify(log) == 2


def test_published_files_cannot_be_changed_removed_or_added(log):
    live.issue(log, NOW, feed(NOW - 60 * 3600, 58))
    path = log / "forecasts/2026-12-24.json"
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        live.append(log, "forecast", "forecasts/2026-12-24.json", {})
    path.write_bytes(original.replace(b"b1", b"b2"))
    with pytest.raises(ValueError, match="differs"):
        live.verify(log)
    path.unlink()
    with pytest.raises(ValueError, match="differs"):
        live.verify(log)
    path.write_bytes(original)
    (log / "forecasts/2026-12-23.json").write_bytes(original)
    with pytest.raises(ValueError, match="missing from the ledger"):
        live.verify(log)


def test_ledger_rejects_rewritten_lines(log):
    for name in ("a", "b"):
        live.append(log, "forecast", f"forecasts/{name}.json", {"name": name})
    lines = (log / "ledger.jsonl").read_bytes().splitlines(keepends=True)
    (log / "ledger.jsonl").write_bytes(lines[0].replace(b'"kind":"forecast"', b'"kind":"forged"') + lines[1])
    with pytest.raises(ValueError, match="broken"):
        live.verify(log)


def test_lost_outcomes_are_recorded_but_outages_are_not(log):
    live.issue(log, NOW, feed(NOW - 60 * 3600, 58))

    def missing(start, stop):
        raise urllib.error.HTTPError("feed", 404, "none", {}, None)
    with pytest.raises(urllib.error.HTTPError):
        live.score(log, NOW + 70 * 3600, missing)
    live.score(log, NOW + 40 * 24 * 3600, missing)
    assert live.summarize(log, NOW + 40 * 24 * 3600)["days"][0]["unscored"] == 1


def test_frozen_constants_match_the_models():
    values = live.constants()
    covariance = np.array(values["velocity_covariance"])
    assert len(values["tcn_calibration"]) == 36 and covariance.shape == (36, 2, 2)
    assert (np.linalg.eigvalsh(covariance) > 0).all()

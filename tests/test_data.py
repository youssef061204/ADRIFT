import datetime as dt
import json

import h5py
import numpy as np
import polars as pl
import pytest
import shapely

from data_pipeline import DATA, SPLITS, land_tree, offshore, read_month, sha, windows


def test_month_validation(tmp_path):
    path = tmp_path / "fixture.nc"
    start = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    with h5py.File(path, "w") as f:
        f["wmo_ID"] = [1, 1, 1, 1, 1, 2, 0, 3]
        f["time"] = [start, start, start+3600, start+3600, start+7200.001,
                     start+21, start, start-3600]
        f["latitude"] = [12, 12, 13, 14, 15, 12, 12, 12]
        f["longitude"] = [180, -180, -179, -179, -178, -178, -178, -178]
    frame, counts = read_month(path, 2024, 1)
    assert frame["time"].to_list() == [start, start+7200]
    assert frame["lon"].to_list() == [-180., -178.]
    assert counts == dict(raw=8, invalid=3, identical_duplicates=1,
                          conflicting_records=2, validated=2)


def test_windows_gap_jump_and_antimeridian():
    # Two segments, separated by a gap; first segment crosses the date line.
    time = np.r_[np.arange(84), np.arange(85, 169)] * 3600
    longitude = ((179.6 + np.arange(168)*0.01 + 180) % 360 - 180).astype(np.float32)
    latitude = np.zeros(168, dtype=np.float32)
    frame = pl.DataFrame({"id": np.ones(168, dtype=np.int64), "time": time,
                          "lat": latitude, "lon": longitude})
    tree = shapely.STRtree([shapely.box(-10, -10, 10, 10)])
    result, stats = windows(frame, tree)
    assert stats["gaps"] == 1 and stats["accepted_windows"] == 2
    assert np.max(np.abs(np.diff(result["xy"][:,:,0], axis=1))) < 2
    assert np.all(result["xy"][:,47] == 0)
    assert np.all(np.diff(result["time"]) == 85*3600)
    longitude[42] = 0
    result, stats = windows(frame.with_columns(pl.Series("lon",longitude)), tree)
    assert stats["jumps"] == 2
    assert len(result["id"]) == 1


@pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="Historical archive is prepared separately")
def test_real_split_integrity():
    manifest = json.loads((DATA / "manifest.json").read_text())
    tree = land_tree(DATA / "raw" / "land.zip")
    for name, (first,last,cap) in SPLITS.items():
        record = manifest["splits"][name]
        path = DATA / f"{name}.npz"
        assert record["sha256"] == sha(path)
        with np.load(path) as data:
            n = record["n"]
            assert data["xy"].shape == (n,84,2)
            assert data["xy"].dtype == np.float32
            assert n > 0 and n <= cap
            assert np.isfinite(data["xy"]).all()
            assert np.all(data["xy"][:,47] == 0)
            assert np.max(np.abs(data["lat"])) <= 75
            assert np.all(offshore(data["lat"], data["lon"], tree))
            low = dt.datetime(first,1,1,tzinfo=dt.timezone.utc).timestamp()
            high = dt.datetime(last+1,1,1,tzinfo=dt.timezone.utc).timestamp()
            assert np.all(data["time"] - 47*3600 >= low)
            assert np.all(data["time"] + 36*3600 < high)
            order = np.lexsort((data["time"], data["id"]))
            same = np.diff(data["id"][order]) == 0
            assert np.all(np.diff(data["time"][order])[same] >= 84*3600)
        assert len(record["months"]) == 12*(last-first+1)
        for name_month, month in record["months"].items():
            assert month["raw"] == sum(month[k] for k in ("invalid", "identical_duplicates", "conflicting_records", "validated"))
            assert (DATA / "raw" / name_month).with_suffix(".nc.sha256").read_text().strip() == month["sha256"]
            assert (DATA / month["parquet"]).is_file()


def test_corrupted_derived_parquet_recovers(tmp_path, monkeypatch):
    import data_pipeline as pipeline

    monkeypatch.setattr(pipeline, "DATA", tmp_path)
    raw = tmp_path / "fixture.nc"
    destination = tmp_path / "fixture.parquet"
    start = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    with h5py.File(raw, "w") as f:
        f["wmo_ID"] = [1, 1]
        f["time"] = [start, start+3600]
        f["latitude"] = [12, 13]
        f["longitude"] = [180, -179]
    digest = sha(raw)
    frame, record = pipeline.validated_month(raw, digest, 2024, 1, destination)
    destination.write_bytes(b"corrupt derived cache")
    restored, restored_record = pipeline.validated_month(raw, digest, 2024, 1, destination)
    assert restored.equals(frame)
    assert sha(destination) == restored_record["parquet_sha256"] == record["parquet_sha256"]
    assert sha(raw) == digest

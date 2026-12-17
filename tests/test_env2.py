import numpy as np
import pytest

from adrift.data import (bilinear, cycle_for, ranges, hash_key, key,
                         wind_for_cycle, atomic_npz, atomic_json)


def test_cycle_cutoff():
    assert cycle_for(np.array([0, 6*3600-1, 6*3600, 86400+5*3600])).tolist() == [-86400,-86400,0,0]


def test_bilinear_exact_and_wrap():
    grid=np.zeros((2,181,360),np.float32)
    grid[0]=np.arange(360,dtype=np.float32)
    grid[1]=np.arange(181,dtype=np.float32)[:,None]
    got=bilinear(grid,np.array([0,0.5]),np.array([0.25,-0.5]))
    np.testing.assert_allclose(got,[[.25,90],[179.5,89.5]])


def test_grib_range_extraction():
    idx="1:10:x:UGRD:10 m above ground:x\n2:40:x:VGRD:10 m above ground:x\n3:90:x:TMP:x"
    assert ranges(idx)==[(10,39),(40,89)]
    with pytest.raises(ValueError):
        ranges("1:0:x:TMP:x\n2:10:x:TMP:x")


def test_hash_is_outcome_independent_and_key_unique():
    assert hash_key(10,20000)==hash_key(10,20000)
    assert len(set(key([1,2],[0,0])))==2


def test_wind_does_not_read_future_and_checks_vintage(monkeypatch):
    import adrift.data as data_module
    def grid(cycle, lead):
        field=np.ones((2,181,360),np.float32)*lead
        return field,{"published":cycle+5*3600+(2*3600 if lead==12 else 0)}
    monkeypatch.setattr(data_module,"download_grid",grid)
    # Two observations at origins six and eight hours on same cycle.
    d=dict(time=np.array([6*3600,8*3600]),lat=np.zeros(2),lon=np.zeros(2),
           xy=np.full((2,84,2),1e9))
    idx,w,mask,published,failed=wind_for_cycle(d,0)
    assert len(failed)==0
    assert idx.tolist()==[0,1]
    assert not mask[0,:6].any()
    assert mask[0,12:].all()
    assert mask[1].all()
    np.testing.assert_allclose(w[1,:,0], np.arange(9,45))
    assert np.all(published[mask] <= np.broadcast_to(d["time"][:,None],mask.shape)[mask])
    assert np.all(w[~mask]==0)


def test_atomic_exports(tmp_path):
    p=tmp_path/"v.npz"
    atomic_npz(p,a=np.arange(4))
    assert np.load(p)["a"].tolist()==list(range(4))
    atomic_npz(p,a=np.arange(6))
    assert np.load(p)["a"].tolist()==list(range(6))
    j=tmp_path/"v.json"
    atomic_json(j,{"ok":True})
    assert '"ok": true' in j.read_text()
    assert not list(tmp_path.glob("*.tmp"))

import numpy as np
import pytest
import torch
from adrift.model import prepare, JointNet, loss, sample_encoded, linear_features
from adrift.training import path_scores


def test_masks_and_gaps():
    history = np.zeros((2,48,2),np.float32)
    history[0,3:6]=np.nan
    strain=np.full((2,48),np.nan,np.float32)
    wind=np.full((2,36,2),np.nan,np.float32)
    h,c,w=prepare(history,np.zeros(2),np.zeros(2),np.zeros(2),strain,wind)
    assert np.isfinite(h).all() and np.isfinite(w).all()
    assert h[0,3:6,2].sum()==0 and h[1,:,2].sum()==48
    assert not h[...,3:].any() and not w.any()
    assert linear_features(h,c,w).shape[0]==2


@pytest.mark.parametrize("mode", ["joint","joint_tcn","joint_full","joint_strain","joint_wind"])
def test_joint_distribution(mode):
    torch.set_num_threads(1)
    h,c,w=prepare(np.zeros((2,48,2)),np.zeros(2),np.zeros(2),np.zeros(2))
    net=JointNet(mode)
    output=net(*[torch.from_numpy(x) for x in (h,c,w)])
    objective=loss(output,torch.zeros((2,72)))
    objective.backward()
    assert objective.isfinite()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    a=sample_encoded(h[:1],c[:1],w[:1],mode,64,np.random.default_rng(4),net.eval())
    b=sample_encoded(h[:1],c[:1],w[:1],mode,64,np.random.default_rng(4),net.eval())
    assert a.shape==(64,36,2) and np.isfinite(a).all() and np.array_equal(a,b)


def test_ablations_ignore_excluded_features():
    h,c,w=prepare(np.zeros((1,48,2)),np.zeros(1),np.zeros(1),np.zeros(1))
    net=JointNet("joint").eval()
    a=net(*map(torch.from_numpy,(h,c,w)))
    h[...,3:]=20
    w[:]=10
    b=net(*map(torch.from_numpy,(h,c,w)))
    assert all(torch.equal(x,y) for x,y in zip(a,b))


def test_metrics_perfect_paths():
    paths=np.zeros((128,36,2))
    row,_=path_scores(paths,paths[0])
    assert row["ade"]==row["energy"]==row["path_energy"]==row["variogram"]==0
    assert row["coverage_90"]==1

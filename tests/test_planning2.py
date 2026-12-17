import numpy as np
import pytest

from adrift.planning import Config, Planner, query_probability, weight_update, exact_small
from adrift.planning_eval import evaluate_policy, evaluate_case


def stationary(points):
    return np.repeat(np.array(points,np.float32)[:,None,:],36,axis=1)


def test_query_sensor_and_posterior():
    paths=stationary([[-10,0],[10,0]])
    p=Planner(paths,config=Config(query_start=0),policy="fixed")
    q={"action":"query","point":[0,0],"normal":[1,0],"threshold":0}
    state=p.apply(q,1)
    assert state["step"]==1
    assert state["spent_km"]==0
    assert state["queried"]
    assert np.allclose(state["weights"],[.15,.85])
    assert np.allclose(query_probability([[-1,0],[1,0]],[1,0],0),[.15,.85])
    with pytest.raises(ValueError):
        p.apply(q,0)


def test_independent_and_blind_ignore_query():
    cloud=stationary([[-10,0],[10,0]])
    q={"action":"query","point":[0,0],"normal":[1,0],"threshold":0}
    for policy,rep in [("fixed","independent"),("blind","coherent")]:
        p=Planner(cloud,policy,rep)
        p.apply(q,1)
        assert np.allclose(p.weights,[.5,.5])


def test_scan_updates_weights_and_uses_budget():
    paths=stationary([[4,0],[30,0]])
    p=Planner(paths,"no_query",config=Config(budget=8))
    a=p.decide()
    p.apply(a)
    assert p.weights.sum()==pytest.approx(1)
    assert p.weights[0]<p.weights[1]
    for _ in range(11):
        p.apply(p.decide())
    assert p.spent<=8.0001


def test_oracle_and_full_width_beam():
    paths=stationary([[2,1],[6,1],[12,-1]])
    c=Config(steps=2,budget=8, width=1000,horizon=2)
    p=Planner(paths,"no_query",config=c)
    oracle=exact_small(paths,c)
    assert p.decide()["gain"]==pytest.approx(oracle,abs=1e-6)


def test_no_query_exact_detection_cost():
    cloud=stationary([[0,0]])
    c=Config(budget=0)
    result=evaluate_policy(cloud,cloud[0],"no_query",config=c)
    assert result["score"]==pytest.approx(1-.15**12)
    assert result["expected_steps"]==pytest.approx(sum(.15**i for i in range(12)))
    assert result["expected_km"]==0


def test_fixed_query_consumes_scan_and_branch_probabilities():
    cloud=stationary([[0,0]])
    c=Config(budget=0,query_start=0,query_end=0)
    a=evaluate_policy(cloud,cloud[0],"fixed",config=c)
    assert a["score"]==pytest.approx(1-.15**11)
    assert a["query_rate"]==pytest.approx(1.)
    assert a["expected_steps"]==pytest.approx(1+sum(.15**i for i in range(11)))


def test_all_policies_bounded():
    paths=stationary([[-4,8],[8,2],[12,12],[0,0]])
    result=evaluate_case(paths,paths[0],config=Config(budget=48))
    for r in result.values():
        assert 0<=r["score"]<=1.
        assert 0<=r["expected_km"]<=48.0001
        assert 0<=r["all_miss_km"]<=48.0001
        assert 0<=r["query_rate"]<=1
        assert 0<=r["expected_steps"]<=12.


def test_zero_likelihood_is_explicit():
    with pytest.raises(ValueError):
        weight_update(np.array([.5,.5]),np.array([0.,0.]))

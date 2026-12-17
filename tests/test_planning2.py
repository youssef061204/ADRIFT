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


def test_query_objective_and_truth_weighted_costs():
    # The noisy sensor splits a symmetric prior equally. Truth on the
    # positive side instead assigns 85% to the longer eastbound route.
    cloud = stationary([[-4, 0], [8, 0]])
    config = Config(steps=2, budget=8, query_start=0, query_end=0)
    decision = Planner(cloud, "fixed", config=config).decide()
    np.testing.assert_allclose([b["next_point"] for b in decision["branches"]], [[-4, 0], [8, 0]], atol=1e-7)
    expected = .85 * (.85 + .15 * np.exp(-18))
    assert decision["gain"] == pytest.approx(expected)
    assert decision["voi"] == pytest.approx(expected - decision["scan_gain"])
    result = evaluate_policy(cloud, cloud[1], "fixed", config=config)
    assert result["score"] == pytest.approx(expected)
    assert result["expected_km"] == pytest.approx(.15 * 4 + .85 * 8)
    assert result["all_miss_km"] == pytest.approx(result["expected_km"])
    assert result["expected_steps"] == 2


def test_hourly_ellipse_area_and_coverage():
    from adrift.evaluation import forecast_metrics

    # Four axis points give sample covariance diag(2/3, 8/3).
    cloud = stationary([[-1, 0], [1, 0], [0, 2], [0, -2]])
    truth = np.zeros((36, 2))
    truth[:18, 0] = np.sqrt(4 * 2 / 3)
    truth[18:, 0] = np.sqrt(5 * 2 / 3)
    metrics = forecast_metrics(cloud, truth)
    assert metrics["area90"] == pytest.approx(np.pi * -2 * np.log(.1) * 4 / 3)
    assert metrics["coverage80"] == 0
    assert metrics["coverage90"] == .5
    assert metrics["coverage95"] == 1

"""Historical truth scoring, exact answer expectation and controlled comparisons.

The planner only receives predicted trajectories. Actual recorded positions enter
this module solely through the simulated sensor likelihood and outcome scoring.
"""
from copy import copy
from dataclasses import replace
from itertools import product
import numpy as np
from .planning import Planner, Config, query_probability


def _clone(planner):
    # Immutable forecast arrays are shared across answer branches.
    branch=copy(planner)
    branch.position=planner.position.copy()
    branch.weights=planner.weights.copy()
    branch.route=planner.route.copy()
    branch.events=planner.events.copy()
    return branch


def evaluate_policy(paths,truth,policy="adaptive",representation="coherent",config=Config(),seed=7291):
    target=np.asarray(truth,dtype=np.float32)
    if target.shape != (36,2):
        raise ValueError("Expected 36 forecast-hour true positions")
    planner=Planner(paths,policy,representation,config,seed)
    def roll(p,answer_weight,alive):
        # answer_weight follows the true sensor channel along the all-miss
        # route; alive also includes the probability of avoiding detection.
        score=km=steps=query_rate=0.
        while p.step<config.steps:
            action=p.decide()
            if action is None:
                p.apply(None)
                continue
            actual=target[24+p.step]
            steps+=alive
            if action["action"]=="query":
                query_rate+=alive
                chance=float(query_probability(actual,action["normal"],action["threshold"],config.reliability))
                values=[]
                for answer,probability in ((0,1-chance),(1,chance)):
                    if probability <= 0:
                        continue
                    branch=_clone(p)
                    # A perfectly reliable sensor may give an answer absent
                    # from the finite forecast cloud. Fail explicitly rather
                    # than silently injecting unrelated trajectories.
                    branch.apply(action,answer)
                    values.append(roll(branch,answer_weight*probability,alive*probability))
                return dict(score=score+sum(v["score"] for v in values),
                    expected_km=km+sum(v["expected_km"] for v in values),
                    expected_steps=steps+sum(v["expected_steps"] for v in values),
                    query_rate=query_rate+sum(v["query_rate"] for v in values),
                    all_miss_km=sum(v["all_miss_km"] for v in values))
            point=np.asarray(action["point"])
            distance=float(np.linalg.norm(point-p.position))
            km+=alive*distance
            hit=config.peak*np.exp(-.5*float(np.sum((actual-point)**2))/config.radius**2)
            score+=alive*hit
            alive*=1-hit
            p.apply(action)
        return dict(score=score,expected_km=km,expected_steps=steps,query_rate=query_rate,
                    all_miss_km=answer_weight*p.spent)
    return roll(planner,1.,1.)


def evaluate_case(paths,truth,seed=7291,*,config=Config(),factorial=False,policies=None):
    """One paired case with a locked seed. Full factorial is an explicit opt-in.

    Primary policies share action set, resources, horizon and sensor.
    Analytic independence retains uniform marginal masses at each future hour.
    """
    results={}
    for policy,representation in (policies or [
        ("no_query","coherent"),("no_query","independent"),
        ("fixed","coherent"),("fixed","independent"),
        ("blind","coherent"),("random","coherent"),("entropy","coherent"),
        ("adaptive","coherent"),("adaptive","independent"),
        ("greedy","coherent"),("mppi","coherent")]):
        results[f"{policy}_{representation}"]=evaluate_policy(paths,truth,policy,representation,config,seed)
    if factorial:
        # Geography is common across treatments; only resource/action factors
        # change. Low budgets without waits may force inactive hours.
        for budget,wait,half,horizon,representation in product(
                (48.,72.,96.),(False,True),(False,True),(1,3,6),("coherent","independent")):
            c=replace(config,budget=budget,wait=wait,half=half,horizon=horizon)
            key=f"factor_{int(budget)}_wait{int(wait)}_half{int(half)}_h{horizon}_{representation}"
            results[key]=evaluate_policy(paths,truth,"no_query",representation,c,seed)
    return results

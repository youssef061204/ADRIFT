"""Resource-constrained trajectory search and one-bit sensing policies.

Positions use the east/north kilometre plane from the forecast. Step zero starts
at hour 24 after the blackout; action zero corresponds to forecast hour 25.
The simulated binary query is stationary and consumes one sensing opportunity.
It reports the side of a line with a predeclared, symmetric error probability.
"""
from dataclasses import dataclass, replace
import math
import numpy as np


@dataclass(frozen=True)
class Config:
    budget: float = 96.
    speed: float = 8.
    radius: float = 2.
    peak: float = .85
    horizon: int = 3
    width: int = 6
    wait: bool = True
    half: bool = True
    reliability: float = .85
    query_start: int = 2
    query_end: int = 7
    steps: int = 12

    def __post_init__(self):
        if not (0 <= self.budget <= self.steps*self.speed and self.speed > 0
                and self.radius > 0 and 0 < self.peak < 1
                and .5 <= self.reliability <= 1
                and self.width >= 1 and self.horizon >= 1 and 1 <= self.steps <= 12):
            raise ValueError("Invalid planner configuration")


POLICIES = ("no_query", "fixed", "random", "entropy", "blind", "adaptive",
            "greedy", "mppi")
NORMALS = np.array([[1.,0.],[0.,1.],[2**-.5,2**-.5],
                    [2**-.5,-2**-.5]],dtype=np.float32)
HEADINGS = np.array([[math.cos(i*math.pi/4),math.sin(i*math.pi/4)] for i in range(8)],dtype=np.float32)


def moves_for(config):
    vectors, costs = [], []
    if config.wait:
        vectors.append([0.,0.])
        costs.append(0.)
    vectors.extend(HEADINGS * config.speed)
    costs.extend([config.speed]*8)
    if config.half:
        vectors.extend(HEADINGS[::2]*config.speed/2)
        costs.extend([config.speed/2]*4)
    return np.array(vectors,dtype=np.float32), np.array(costs,dtype=np.float32)


def query_probability(points, normal, threshold, reliability=.85):
    """P(answer=1|position), symmetric binary-sensor error."""
    side = np.asarray(points,dtype=np.float32) @ np.asarray(normal,dtype=np.float32) >= threshold
    return np.where(side,reliability,1-reliability)


def weight_update(weights, likelihood):
    """Normalize log likelihoods safely, including zero-probability events."""
    with np.errstate(divide="ignore"):
        log_w = np.log(weights) + np.log(likelihood)
    maximum = np.max(log_w)
    if not np.isfinite(maximum):
        raise ValueError("Observation impossible in ensemble")
    posterior = np.exp(log_w-maximum)
    return (posterior/posterior.sum(dtype=np.float64)).astype(np.float32)


class Planner:
    def __init__(self, paths, policy="adaptive", representation="coherent",
                 config=Config(), seed=7291):
        if policy not in POLICIES or representation not in ("coherent","independent"):
            raise ValueError("Unrecognized policy or forecast representation")
        trajectories = np.asarray(paths,dtype=np.float32)
        if trajectories.ndim != 3 or trajectories.shape[1:] != (36,2) or not len(trajectories) or not np.isfinite(trajectories).all():
            raise ValueError("Expected finite [N,36,2] forecast positions")
        self.paths = trajectories
        self.cloud = np.ascontiguousarray(trajectories[:,24:24+config.steps].transpose(1,2,0))
        self.config = config
        self.policy = policy
        self.representation = representation
        self.seed = int(seed)
        self.position = np.zeros(2,dtype=np.float32)
        self.route = [[0.,0.]]
        self.weights = np.full(len(trajectories),1/len(trajectories),dtype=np.float32)
        self.prior = self.weights.copy()
        self.spent = 0.
        self.step = 0
        self.queried = False
        self.events = []
        self.vectors,self.costs = moves_for(config)
        self.random_query_step = config.query_start + self.seed % max(1,config.query_end-config.query_start+1)
        self.random_normal = self.seed % len(NORMALS)
        self.survival = 1.

    def _hit(self, points, hour):
        east,north = self.cloud[hour]
        return self.config.peak*np.exp(-.5*((east[None,:]-points[:,0,None])**2+
                         (north[None,:]-points[:,1,None])**2)/self.config.radius**2)

    def _beam(self, pos, weights, step, remaining, depth=None, width=None):
        """Rank legal roots by feasible rollout gain over a fixed horizon.

        Mass is the conditional all-miss probability per trajectory. Prune
        only after recording the completed rollout depth. Stable ordering
        makes ties deterministic and reproducible in browser fixtures.
        """
        depth = min(depth or self.config.horizon,self.config.steps-step)
        width = width or self.config.width
        if depth <= 0:
            return [],0.
        positions = np.asarray(pos,dtype=np.float32)[None,:]
        budgets = np.asarray([remaining],dtype=np.float32)
        masses = np.asarray(weights,dtype=np.float32)[None,:]
        root_indices = np.zeros(1,dtype=np.int32)
        best = {}
        for offset in range(depth):
            legal = budgets[:,None] >= self.costs[None,:]-1e-5
            # When no move is feasible (e.g. no-wait with exhausted budget),
            # no future scan is possible. Preserve the completed prefix.
            parents, actions = np.nonzero(legal)
            if not len(parents):
                break
            next_positions = positions[parents]+self.vectors[actions]
            next_budget = budgets[parents]-self.costs[actions]
            hit = self._hit(next_positions,step+offset)
            if self.representation == "independent":
                hit = hit.mean(axis=1,keepdims=True)
            next_mass = masses[parents]*(1-hit)
            gains = 1-next_mass.sum(axis=1,dtype=np.float64)
            roots = actions if offset == 0 else root_indices[parents]
            for idx,gain in zip(roots,gains):
                best[int(idx)] = max(best.get(int(idx),0.),float(gain))
            keep = np.argsort(-gains,kind="stable")[:width]
            positions,budgets,masses,root_indices = (next_positions[keep],
                next_budget[keep],next_mass[keep],roots[keep])
        proposals = []
        for i,gain in sorted(best.items(),key=lambda kv:(-kv[1],kv[0])):
            point = pos+self.vectors[i]
            immediate = float(np.dot(weights,self._hit(point[None,:],step)[0]))
            proposals.append({"action":"scan","point":point.tolist(),"cost":float(self.costs[i]),
                              "gain":gain,"immediate_gain":immediate})
        return proposals, proposals[0]["gain"] if proposals else 0.

    def _mppi(self):
        """Seeded sampling-based path integral control on legal action sequences."""
        rng=np.random.default_rng(self.seed+7919*self.step)
        horizon=min(self.config.horizon,self.config.steps-self.step)
        count=128
        actions=rng.integers(len(self.costs),size=(count,horizon))
        # Uniform independent proposal over discrete heading primitives.
        for i in range(min(len(self.costs),count)):
            actions[i,0]=i
        pos=np.repeat(self.position[None,:],count,axis=0)
        budgets=np.full(count,self.config.budget-self.spent)
        mass=np.repeat(self.weights[None,:],count,axis=0)
        alive=np.ones(count,dtype=bool)
        for offset in range(horizon):
            choice=actions[:,offset]
            costs=self.costs[choice]
            alive &= costs<=budgets+1e-5
            pos+=self.vectors[choice]
            budgets-=costs
            hit=self._hit(pos,self.step+offset)
            if self.representation=="independent":
                hit=hit.mean(axis=1,keepdims=True)
            mass*=1-hit*alive[:,None]
        gains=1-mass.sum(axis=1,dtype=np.float64)
        valid=self.costs[actions[:,0]] <= self.config.budget-self.spent+1e-5
        if not valid.any():
            return None
        # Path-integral exponential utility weights aggregate by first action.
        utility=np.where(valid,np.exp((gains-gains.max())/.05),0)
        votes=np.bincount(actions[:,0],weights=utility,minlength=len(self.costs))
        choice=int(np.argmax(votes))
        point=self.position+self.vectors[choice]
        return {"action":"scan","point":point.tolist(),"cost":float(self.costs[choice]),
                "gain":float(gains[(actions[:,0]==choice)&valid].max()),
                "immediate_gain":float(np.dot(self.weights,self._hit(point[None,:],self.step)[0]))}

    def _query(self,normal,threshold,depth):
        p = query_probability(self.cloud[self.step].T,normal,threshold,self.config.reliability)
        probability=float(np.dot(self.weights,p))
        branches=[]
        for answer,q in ((0,1-p),(1,p)):
            chance=float(np.dot(self.weights,q))
            if chance <= 1e-12:
                branches.append({"answer":answer,"probability":0.,"gain":0.,"route":[]})
                continue
            posterior=weight_update(self.weights,q)
            if self.representation=="independent" or self.policy=="blind":
                posterior=self.prior
                if self.policy=="blind" and self.representation=="coherent":
                    posterior=self.weights
            candidates,gain=self._beam(self.position,posterior,self.step+1,
                    self.config.budget-self.spent,depth=depth-1) if depth>1 else ([],0.)
            branches.append({"answer":answer,"probability":chance,"gain":gain,
                             "next_point":candidates[0]["point"] if candidates else None})
        gain=sum(b["probability"]*b["gain"] for b in branches)
        entropy=0. if probability in (0,1) else -(probability*math.log(probability)+(1-probability)*math.log(1-probability))
        return {"action":"query","point":self.position.tolist(),"normal":np.asarray(normal).tolist(),
                "threshold":float(threshold),"cost":0.,"gain":gain,
                "answer_probability":probability,"entropy":entropy,"branches":branches}

    def decide(self):
        if self.step>=self.config.steps:
            return None
        depth=1 if self.policy=="greedy" else min(self.config.horizon,self.config.steps-self.step)
        proposals,scan_gain=self._beam(self.position,self.weights,self.step,
                              self.config.budget-self.spent,depth=depth)
        if self.policy=="mppi":
            return self._mppi()
        scan=proposals[0] if proposals else None
        if (self.queried or self.policy in ("no_query","greedy")
                or (self.policy=="adaptive" and self.representation=="independent" and self.config.wait)
                or not self.config.query_start<=self.step<=self.config.query_end):
            return scan
        fixed_step=min(4,self.config.query_end)
        if self.policy in ("fixed","blind","entropy") and self.step!=max(self.config.query_start,fixed_step):
            return scan
        if self.policy=="random" and self.step!=self.random_query_step:
            return scan
        if self.policy in ("fixed","blind"):
            choices=[self._query(NORMALS[0],0.,depth)]
        elif self.policy=="random":
            normal=NORMALS[self.random_normal]
            threshold=float(np.mean(self.cloud[self.step].T@normal))
            choices=[self._query(normal,threshold,depth)]
        else:
            choices=[]
            for normal in NORMALS:
                values=self.cloud[self.step].T@normal
                order=np.argsort(values,kind="stable")
                midpoint=np.searchsorted(np.cumsum(self.weights[order],dtype=np.float64),.5)
                threshold=float(values[order[min(midpoint,len(order)-1)]])
                choices.append(self._query(normal,threshold,depth))
        chosen=max(choices,key=lambda q:q["entropy"] if self.policy=="entropy" else q["gain"])
        chosen["scan_gain"]=scan_gain
        chosen["voi"]=chosen["gain"]-scan_gain
        if self.policy=="adaptive" and chosen["voi"]<=1e-8:
            return scan
        return chosen

    def apply(self,decision,answer=None):
        if self.step>=self.config.steps:
            raise ValueError("Mission already complete")
        if decision is None:
            # A no-wait configuration can exhaust its movement allocation.
            # Idling without a sensor is an absorbing no-resource action.
            event={"action":"idle","point":self.position.tolist(),"cost":0.}
        else:
            event=dict(decision)
            point=np.asarray(event["point"],dtype=np.float32)
            if not np.isfinite(point).all() or point.shape!=(2,):
                raise ValueError("Invalid waypoint")
            if event["action"]=="scan":
                cost=float(np.linalg.norm(point-self.position))
                if cost>self.config.speed+1e-4 or self.spent+cost>self.config.budget+1e-4:
                    raise ValueError("Travel budget exceeded")
                self.spent+=cost
                miss=1-self._hit(point[None,:],self.step)[0]
                probability=float(np.dot(self.weights,miss))
                self.survival*=probability
                if self.representation=="coherent":
                    self.weights=weight_update(self.weights,miss)
                self.position=point
                event["cost"]=cost
            elif event["action"]=="query":
                if self.queried or answer not in (0,1) or not np.allclose(point,self.position):
                    raise ValueError("Query requires one answer and stationary position")
                p=query_probability(self.cloud[self.step].T,event["normal"],event["threshold"],self.config.reliability)
                if self.representation=="coherent" and self.policy!="blind":
                    self.weights=weight_update(self.weights,p if answer else 1-p)
                self.queried=True
                event["answer"]=int(answer)
            else:
                raise ValueError("Unknown action")
        self.step+=1
        self.route.append(self.position.tolist())
        self.events.append(event)
        return self.snapshot()

    def snapshot(self):
        return {"step":self.step,"route":[p.copy() for p in self.route],"position":self.position.tolist(),
                "spent_km":self.spent,"remaining_km":max(0.,self.config.budget-self.spent),
                "queried":self.queried,"weights":self.weights.tolist(),
                "effective_particles":float(1/np.square(self.weights.astype(float)).sum()),
                "expected":float(1-self.survival),"events":[e.copy() for e in self.events]}


def exact_small(paths,config,representation="coherent"):
    """Exhaustive no-query oracle for small configurable horizons."""
    if config.steps>4:
        raise ValueError("Oracle limited to four movement steps")
    p=Planner(paths,"no_query",representation,config)
    def walk(pos,weights,step,remaining,mass):
        if step==config.steps:
            return mass
        values=[mass]
        for move,cost in zip(p.vectors,p.costs):
            if cost>remaining+1e-5:
                continue
            target=pos+move
            hit=p._hit(target[None,:],step)[0]
            if representation=="independent":
                hit=np.full_like(hit,hit.mean())
            miss=1-hit
            probability=float(np.dot(weights,miss))
            posterior=weight_update(weights,miss)
            values.append(walk(target,posterior,step+1,remaining-cost,mass*probability))
        return min(values)
    return 1-walk(p.position,p.weights,0,config.budget,1.)

"""Finite-horizon search on paths in an offshore east/north tangent plane."""
from dataclasses import dataclass

import numpy as np

STRATEGIES = ("coherent", "shuffled", "independent", "greedy", "pursuit", "square", "sweep")
angles = np.arange(8) * np.pi / 4
directions = np.column_stack((np.cos(angles), np.sin(angles)))
MOVES = np.vstack((np.zeros(2), directions, directions[::2] / 2)).astype("f")


@dataclass(frozen=True)
class Sensor:
    speed: float = 8
    radius: float = 2
    peak: float = .85
    horizon: int = 3
    width: int = 6

    def probability(self, distance_squared):
        return self.peak * np.exp(distance_squared * (-.5 / self.radius**2))


def ensemble(paths, strategy, seed):
    if strategy != "shuffled":
        return paths
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(hour) for hour in paths.transpose(1,0,2)], axis=1)


def detection(truth, route, sensor=Sensor()):
    if len(route) == 1:
        return 0.
    errors = np.asarray(route[1:]) - truth[24:23+len(route)]
    return float(1 - np.prod(1 - sensor.probability((errors**2).sum(1)), dtype=float))


def clip(displacement, speed):
    return displacement * (speed / max(speed, np.linalg.norm(displacement)))


class Search:
    """The planner has no access to future measurements or scenario identifiers."""

    def __init__(self, paths, strategy="coherent", sensor=Sensor()):
        self.cloud = np.ascontiguousarray(paths[:,24:].transpose(1,2,0), dtype="f")
        self.strategy = strategy
        self.sensor = sensor
        self.route = [np.zeros(2)]
        self.weights = np.full(len(paths), 1 / len(paths), dtype="f")
        self.survival = 1.

    def likelihood(self, points, hour):
        east, north = self.cloud[hour]
        x, y = points.T
        return self.sensor.probability((east - x[:,None])**2 + (north - y[:,None])**2)

    def propose(self):
        hour = len(self.route)-1
        if hour >= 12:
            return []
        start = self.route[-1]
        speed = self.sensor.speed
        if self.strategy in ("square","sweep","pursuit"):
            if self.strategy == "pursuit":
                move = clip(np.sum(self.cloud[hour]*self.weights,axis=1)-start,speed)
            else:
                headings = ([0,2,4,4,6,6,0,0,0,2,2,2] if self.strategy=="square"
                            else [0,0,0,2,4,4,4,2,0,0,0,2])
                move = directions[headings[hour]] * speed
            point = start + move
            gain = np.sum(self.weights * self.likelihood(point[None],hour))
            return [(point,float(gain))]

        # Rank first moves by their best surviving continuation. Each row holds
        # path masses conditional on past scans, unnormalized within the beam.
        positions = start[None]
        mass = self.weights[None]
        depth = 1 if self.strategy=="greedy" else min(self.sensor.horizon,12-hour)
        moves = speed * MOVES
        for offset in range(depth):
            positions = (positions[:,None,:] + moves).reshape(-1,2)
            hit = self.likelihood(positions,hour+offset)
            if self.strategy=="independent":
                hit = hit.mean(axis=1,keepdims=True)
            mass = mass.repeat(len(moves),axis=0) * (1-hit)
            gains = 1 - mass.sum(axis=1,dtype=float)
            if offset==0:
                origins = np.arange(len(moves))
                best = gains.copy()
            else:
                origins = origins.repeat(len(moves))
                np.maximum.at(best,origins,gains)
            keep = np.argsort(-gains,kind="stable")[:self.sensor.width]
            positions, mass, origins = positions[keep],mass[keep],origins[keep]
        return [(start+moves[i],float(np.clip(best[i],0,1))) for i in np.argsort(-best,kind="stable")]

    def advance(self, point=None):
        hour = len(self.route)-1
        if hour>=12:
            raise ValueError("Mission complete")
        point = np.asarray(self.propose()[0][0] if point is None else point, dtype=float)
        if point.shape!=(2,) or not np.isfinite(point).all() or np.linalg.norm(point-self.route[-1])>self.sensor.speed+1e-5:
            raise ValueError("Waypoint exceeds the one-hour travel budget")
        miss = 1 - self.likelihood(point[None],hour)[0]
        posterior = self.weights * miss
        total = posterior.sum(dtype=float)
        self.survival *= min(1., total / self.weights.sum(dtype=float))
        if self.strategy!="independent":
            self.weights = posterior/total
        self.route.append(point)


def simulate(paths,strategy,sensor=Sensor()):
    search = Search(paths,strategy,sensor)
    for _ in range(12):
        search.advance()
    return np.asarray(search.route)

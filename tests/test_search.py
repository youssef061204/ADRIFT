import numpy as np
import pytest
from search import Search, Sensor, detection, ensemble, simulate, STRATEGIES


def test_detection_absolute_hour_and_product():
    truth = np.full((36, 2), 100.)
    truth[24:26] = 0
    route = np.zeros((3, 2))
    sensor = Sensor(peak=.8)
    assert detection(truth, route, sensor) == pytest.approx(1 - .2**2)
    assert detection(truth, route[:1], sensor) == 0


def test_shuffling_preserves_hourly_marginals():
    paths = np.random.default_rng(8).normal(size=(32, 36, 2))
    shuffled = ensemble(paths, 'shuffled', 42)
    assert not np.array_equal(shuffled, paths)
    for hour in range(36):
        np.testing.assert_array_equal(paths[np.argsort(paths[:, hour, 0]), hour], shuffled[np.argsort(shuffled[:, hour, 0]), hour])
    np.testing.assert_array_equal(shuffled, ensemble(paths, 'shuffled', 42))


def test_miss_updates_posterior_and_survival():
    paths = np.zeros((2, 36, 2))
    paths[1, :, 0] = 100
    sensor = Sensor(peak=.8)
    search = Search(paths, 'coherent', sensor)
    search.advance(np.zeros(2))
    assert search.survival == pytest.approx(.6)
    np.testing.assert_allclose(search.weights, [1/6, 5/6], rtol=1e-6)
    search.advance(np.zeros(2))
    assert search.survival == pytest.approx(.52)
    independent = Search(paths, 'independent', sensor)
    independent.advance(np.zeros(2))
    np.testing.assert_array_equal(independent.weights, [.5, .5])


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_route_speed_and_length(strategy):
    paths = np.random.default_rng(0).normal(size=(16, 36, 2)) * 5
    sensor = Sensor(speed=4, width=2, horizon=2)
    route = simulate(paths, strategy, sensor)
    assert route.shape == (13, 2)
    assert np.isfinite(route).all()
    assert np.all(np.linalg.norm(np.diff(route, axis=0), axis=1) <= sensor.speed + 1e-5)


def test_invalid_waypoint_rejected_without_state_change():
    search = Search(np.zeros((3, 36, 2)))
    for point in ([9, 0], [float('nan'), 0], [0, 0, 0]):
        with pytest.raises(ValueError):
            search.advance(point)
    assert len(search.route) == 1
    assert search.survival == 1


def test_planner_chooses_stationary_target():
    search = Search(np.zeros((32, 36, 2)))
    point, gain = search.propose()[0]
    np.testing.assert_array_equal(point, [0, 0])
    assert gain == pytest.approx(1 - (1 - search.sensor.peak)**search.sensor.horizon, abs=1e-6)

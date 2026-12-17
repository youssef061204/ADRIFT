"""Analytic checks for the locked evaluation statistics, using synthetic paths."""
import hashlib
import numpy as np
import pytest
from evaluate import interval, metrics, select, summarize


def test_perfect_forecast_metrics():
    truth = np.zeros((36, 2))
    result = metrics(np.zeros((4, 36, 2)), truth)
    assert result == dict(ade=0., fde=0., energy=0., coverage=1., area=0., h6=0., h12=0., h24=0.)


def test_energy_and_ellipse_known_values():
    # Four particles at opposite compass bearings, with opposite bearings paired.
    samples = np.repeat(np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])[:, None], 36, axis=1)
    result = metrics(samples, np.zeros((36, 2)))
    assert result['ade'] == 0
    assert result['fde'] == 0
    assert result['coverage'] == 1
    assert result['area'] == pytest.approx(np.pi * 4.60517 * 2 / 3)
    assert result['energy'] == 0
    shifted = metrics(samples, np.repeat([[3., 0.]], 36, axis=0))
    assert shifted['coverage'] == 0
    assert shifted['ade'] == 3
    assert shifted['fde'] == 3
    assert shifted['h6'] == shifted['h12'] == shifted['h24'] == 3


def test_selected_rows_are_hash_sorted_and_unique():
    data = dict(id=np.array([1, 1, 2, 3, 2]), time=np.array([100, 200, 300, 400, 500]))
    chosen = select(data)
    expected = sorted(range(len(data['id'])), key=lambda i: hashlib.sha256(f"{data['id'][i]}:{data['time'][i]}".encode()).digest())
    unique = []
    for i in expected:
        if data['id'][i] not in {data['id'][j] for j in unique}:
            unique.append(i)
    assert chosen == unique


def test_bootstrap_constant_and_reproducible():
    assert interval([.125] * 10) == dict(mean=.125, low=.125, high=.125)
    data = [.125, .25, .5, -.25]
    assert interval(data) == interval(data)
    assert interval(data)['mean'] == np.mean(data)


def test_paired_summary_and_sensitivity_subset():
    rows = []
    for i in range(3):
        score = {'coherent': .4 + i / 10, 'shuffled': .3 + i / 10}
        if i == 0:
            score['raw'] = .2
        rows.append(dict(scores=score, travel={k: 10. for k in score}, hours={k: 3. for k in score},
                         models={'physics': {'ade': 3.}}, unseen=i==0, latitude=0., fast=False))
    result = summarize(rows)
    assert result['count'] == 3
    assert result['delta']['mean'] == pytest.approx(.1)
    assert result['delta']['low'] == pytest.approx(.1)
    assert result['delta']['high'] == pytest.approx(.1)
    strategies = {v['name']:v for v in result['strategies']}
    assert strategies['raw']['count'] == 1
    assert strategies['raw']['difference']['mean'] == pytest.approx(-.2)
    assert strategies['shuffled']['difference']['mean'] == pytest.approx(-.1)

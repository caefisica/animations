import numpy as np
import pytest

from animations import chua_sim as ch

START = np.array([1.1483, -0.0054, -0.2084])


def settled():
    return ch.settle(START, 200.0, 0.005)


def test_orbit_visits_both_scrolls_and_stays_bounded():
    points = ch.orbit(settled(), 100000, 0.005)
    assert np.abs(points[:, 0]).max() < 3
    assert points[:, 0].min() < -0.5 and points[:, 0].max() > 0.5


def test_exponents_match_the_known_values_and_the_divergence():
    start = settled()
    exponents = ch.lyapunov(start, 1500.0, 0.005)
    assert exponents[0] == pytest.approx(0.43, abs=0.04)
    assert exponents[1] == pytest.approx(0.0, abs=0.03)
    mean_trace = ch.divergence(ch.orbit(start, 200000, 0.005))
    assert exponents.sum() == pytest.approx(mean_trace, abs=0.15)

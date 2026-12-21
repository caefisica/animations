import numpy as np
import pytest

from animations import rossler_sim as ro

START = np.array([1.0, 1.0, 0.1])


def test_orbit_stays_bounded():
    points = ro.orbit(ro.settle(START, 200.0, 0.01), 20000, 0.01)
    assert np.abs(points[:, :2]).max() < 15
    assert 0 < points[:, 2].max() < 40


def test_exponents_match_the_known_values_and_the_divergence():
    start = ro.settle(START, 200.0, 0.01)
    exponents = ro.lyapunov(start, 1500.0, 0.01)
    assert exponents[0] == pytest.approx(0.07, abs=0.02)
    assert exponents[1] == pytest.approx(0.0, abs=0.02)
    mean_trace = ro.divergence(ro.orbit(start, 150000, 0.01))
    assert exponents.sum() == pytest.approx(mean_trace, abs=0.1)

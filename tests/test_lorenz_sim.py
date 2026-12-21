import numpy as np
import pytest

from animations import chaos
from animations import lorenz_sim as lz

START = np.array([1.0, 1.0, 1.0])


def test_orbit_stays_on_the_attractor():
    points = lz.orbit(lz.settle(START, 20.0, 0.005), 4000, 0.005)
    assert points[:, 2].min() > 0
    assert np.abs(points[:, 0]).max() < 25


def test_largest_exponent_and_volume_contraction():
    exponents = lz.lyapunov(START, 300.0, 0.005)
    assert exponents[0] == pytest.approx(0.9056, abs=0.03)
    assert exponents[1] == pytest.approx(0.0, abs=0.03)
    assert exponents.sum() == pytest.approx(-(10 + 1 + 8 / 3), abs=1e-3)


def test_kaplan_yorke_dimension():
    assert chaos.kaplan_yorke(np.array([0.9056, 0.0, -14.5723])) == pytest.approx(2.0621, abs=1e-3)

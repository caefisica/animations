import numpy as np
import pytest

from animations import thomas_sim as th


def test_orbit_stays_bounded_and_fast_enough_to_move():
    start = th.settle(np.array([0.1, 0.0, 0.0]), 400.0, 0.02)
    points = th.orbit(start, 5000, 0.02)
    assert np.abs(points).max() < 6
    speeds = th.speed(points)
    assert 0.0 < speeds.min() and speeds.max() == pytest.approx(1.7, abs=0.2)


def test_exponents_sum_to_minus_three_b():
    start = th.settle(np.array([0.1, 0.0, 0.0]), 400.0, 0.02)
    exponents = th.lyapunov(start, 400.0, 0.02)
    assert exponents.sum() == pytest.approx(-3 * th.B, abs=1e-3)
    assert exponents[0] > 0 > exponents[2]


def test_page_view_is_orthonormal_and_inside_the_frame():
    assert th.VIEW @ th.VIEW.T == pytest.approx(np.eye(2), abs=1e-9)
    start = th.settle(np.array([0.1, 0.0, 0.0]), 400.0, 0.02)
    xy = th.page(th.orbit(start, 5000, 0.02))
    assert np.abs(xy[:, 0]).max() < 4
    assert -3.6 < xy[:, 1].min() and xy[:, 1].max() < 4.2

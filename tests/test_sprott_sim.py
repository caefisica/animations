import numpy as np

from animations import sprott_sim as sp


def test_exponents_and_volume_contraction():
    start = sp.settle(np.array([0.05, 0.0, 0.0]), 300.0, 0.005)
    exponents = sp.lyapunov(start, 1500.0, 0.005)
    assert 0.03 < exponents[0] < 0.09
    assert abs(exponents[1]) < 0.02
    assert abs(exponents.sum() - sp.divergence()) < 0.01


def test_page_stays_in_frame():
    start = sp.settle(np.array([0.05, 0.0, 0.0]), 300.0, 0.005)
    points = sp.orbit(start, 60000, 0.005)
    for share in (0.4, 0.7, 0.925):
        xy = sp.page(points, share)
        assert np.abs(xy[:, 0]).max() < 4.5
        assert xy[:, 1].min() > -3.5 and xy[:, 1].max() < 4.5
        assert np.allclose(sp.view(share) @ sp.view(share).T, np.eye(2))

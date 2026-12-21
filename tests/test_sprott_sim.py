import numpy as np

from animations import sprott_sim as sp


def test_exponents_and_volume_contraction():
    start = sp.settle(np.array([0.05, 0.0, 0.0]), 300.0, 0.005)
    exponents = sp.lyapunov(start, 1500.0, 0.005)
    assert 0.03 < exponents[0] < 0.09
    assert abs(exponents[1]) < 0.02
    assert abs(exponents.sum() - sp.divergence()) < 0.01

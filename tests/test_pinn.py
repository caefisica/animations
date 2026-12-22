import numpy as np
import pytest

from animations import pinn_training as pinn


@pytest.mark.parametrize("informed", [False, True])
def test_the_gradient_is_the_slope_of_the_loss(informed):
    network = pinn.Network(3)
    data = pinn.measurements()
    _, gradients = pinn.loss(network, informed, *data)
    rng = np.random.default_rng(5)
    step = 1e-5
    for values, gradient in zip(network.parameters, gradients, strict=True):
        way = rng.normal(size=values.shape)
        values += step * way
        above, _ = pinn.loss(network, informed, *data)
        values -= 2 * step * way
        below, _ = pinn.loss(network, informed, *data)
        values += step * way
        assert (gradient * way).sum() == pytest.approx(
            (above - below) / (2 * step), rel=1e-5, abs=1e-9
        )


def test_the_pendulum_swings_with_the_period_of_its_angle():
    t = np.linspace(0, pinn.SPAN, 60001)
    angle = pinn.exact(t)
    down = t[1:][(angle[:-1] > 0) & (angle[1:] <= 0)]
    # T = 2 pi / (w agm(1, cos(a/2))), exact for a release at angle a.
    a, b = 1.0, np.cos(pinn.START / 2)
    for _ in range(6):
        a, b = (a + b) / 2, np.sqrt(a * b)
    period = 2 * np.pi / (np.sqrt(pinn.STIFFNESS) * a)
    assert np.diff(down) == pytest.approx(period, abs=1.5e-4)  # the grid is 1e-4

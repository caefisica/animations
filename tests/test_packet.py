import numpy as np
import pytest

from animations import packet_sim as sim


def residual(packet, x, time, dt=1e-4):
    """How far a packet is from i dpsi/dt = -1/2 d2psi/dx2."""
    step = x[1] - x[0]
    now = packet(x, time)
    rate = (packet(x, time + dt) - packet(x, time - dt)) / (2 * dt)
    bend = (now[2:] - 2 * now[1:-1] + now[:-2]) / step**2
    return np.abs(1j * rate[1:-1] + bend / 2).max()


def test_the_packets_solve_the_free_schrodinger_equation():
    x = np.arange(-12, 12, 0.005)
    width = 1.3
    tau = 2 * width**2
    assert residual(lambda x, t: sim.gaussian(x, width, 2.0, t / tau), x, 1.5) < 1e-3
    assert residual(sim.airy_packet, x, 1.5) < 1e-3


def test_the_gaussian_moves_at_its_group_velocity_and_spreads():
    x = np.linspace(-20, 80, 20001)
    width, k, time = 1.5, 3.0, 2.0
    density = np.abs(sim.gaussian(x, width, k, time)) ** 2
    density /= density.sum()
    mean = (x * density).sum()
    assert mean == pytest.approx(k * time * 2 * width**2)
    deviation = np.sqrt(((x - mean) ** 2 * density).sum())
    assert deviation == pytest.approx(width * sim.spread(time))


def test_airy_takes_its_tabulated_values():
    z = np.array([-10, -5, -1, 0, 1, 5, 10])
    expected = [
        0.04024123,
        0.35076101,
        0.53556088,
        0.35502805,
        0.13529242,
        1.08344e-4,
        1.10475e-10,
    ]
    assert sim.airy(z) == pytest.approx(expected, rel=1e-5)


def test_airy_joins_smoothly_where_the_method_changes():
    for edge in (-sim.SERIES, sim.SERIES):
        inside, outside = sim.airy(np.array([edge, edge * (1 + 1e-9)]))
        assert inside == pytest.approx(outside, rel=1e-5)


def test_waves_in_phase_add_up_only_at_the_centre():
    waves = 1 + 0.01 * (np.arange(20) - 9.5)
    sums = np.abs(sim.superposition(np.array([0.0, 200.0]), waves, np.ones(20)))
    assert sums[0] == pytest.approx(1)
    assert sums[1] < 0.1

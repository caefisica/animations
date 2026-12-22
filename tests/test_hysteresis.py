import numpy as np
import pytest

from animations import hysteresis_sim as sim


def test_two_joined_spins_feel_exchange_anisotropy_and_field():
    """One step against the equation written out by hand for a pair of spins."""
    spins = np.array([[0.6, 0.0, 0.8], [0.0, -0.6, -0.8]])
    pulls = np.array([-3.0, -3.0])
    field = np.array([0.5, 0.0, 1.0])
    out = np.empty_like(spins)
    sim.slope(spins, np.array([0, 1, 2]), np.array([1, 0]), pulls, field, out)
    for one, other, got in zip(spins, spins[::-1], out, strict=True):
        easy = np.array([0, 0, 2 * sim.UNIAXIAL / sim.SPIN * one[2]])
        torque = np.cross(one, -3 * other + field + easy)
        whole = torque + sim.DAMPING * np.cross(one, torque)
        assert got == pytest.approx(-sim.GYRATION / (1 + sim.DAMPING**2) * whole)


def test_moment_holds_below_the_turning_field_and_turns_above_it():
    wires = sim.wiring()
    for tesla, turns in ((0.6, False), (3.0, True)):
        spins = sim.start()
        sim.advance(spins, *wires, -tesla * sim.AXIS, 40_000)
        assert (spins[:, 2].mean() < 0) == turns


def test_coercivity_is_read_between_two_fields():
    along = np.where(np.arange(121) < 80, 0.3, -0.1)
    assert sim.coercivity(along) == pytest.approx(0.95 + 0.05 * 0.75)

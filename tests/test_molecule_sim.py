import numpy as np
import pytest

from animations import molecule_sim as sim

DISTANCES = np.arange(0.4, 4, 0.001)


def test_h2_plus_binds_at_the_textbook_distance() -> None:
    bonding, antibonding = sim.levels(DISTANCES)
    assert DISTANCES[bonding.argmin()] == pytest.approx(1.32, abs=0.005)
    assert sim.ATOM - bonding.min() == pytest.approx(1.76, abs=0.01)
    assert (antibonding > sim.ATOM).all()


def test_antibonding_rises_more_than_bonding_falls() -> None:
    bonding, antibonding = sim.levels(1.32)
    assert antibonding - sim.ATOM > sim.ATOM - bonding


def test_levels_meet_when_the_atoms_part() -> None:
    assert sim.levels(12.0) == pytest.approx((sim.ATOM, sim.ATOM), abs=1e-3)


def test_density_doubles_midway_in_the_bond() -> None:
    on_axis = sim.densities(np.array([0.0]), 1.32)
    assert on_axis["bonding"] == pytest.approx(2 * on_axis["atoms"])
    assert on_axis["antibonding"] == pytest.approx(0)


def test_h2_matches_published_sto_3g_full_ci() -> None:
    near = np.arange(0.70, 0.77, 0.005)
    energies = [sim.hydrogen(distance) for distance in near]
    assert near[np.argmin(energies)] == pytest.approx(0.735, abs=0.005)
    total = min(energies) / sim.HARTREE + 2 * sim.lone()
    assert total == pytest.approx(-1.1373, abs=2e-4)
    assert sim.hydrogen(8.0) == pytest.approx(0, abs=1e-3)

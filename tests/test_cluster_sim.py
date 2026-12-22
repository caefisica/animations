import numpy as np
import pytest

from animations import cluster_sim as sim


def warm(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    places = sim.crystal() + rng.normal(0, 0.01, (sim.ATOMS, 3))
    return places, rng.normal(0, np.sqrt(30 / sim.MASS), places.shape)


def test_the_force_is_the_slope_of_the_energy():
    places, _ = warm()
    pull, _ = sim.forces(places)
    nudge = 1e-6
    for atom, axis in [(0, 0), (41, 1), (99, 2)]:
        ahead, behind = places.copy(), places.copy()
        ahead[atom, axis] += nudge
        behind[atom, axis] -= nudge
        slope = (sim.forces(ahead)[1] - sim.forces(behind)[1]) / (2 * nudge)
        assert pull[atom, axis] == pytest.approx(-slope, rel=1e-4)


def test_energy_holds_without_the_thermostat():
    places, speeds = warm()
    pull, potential = sim.forces(places)
    before = potential + sim.kinetic(speeds)
    for _ in range(1000):
        places, speeds, pull, potential = sim.advance(places, speeds, pull)
    assert potential + sim.kinetic(speeds) == pytest.approx(before, rel=1e-3)


def test_walls_send_an_atom_back():
    places = np.zeros((sim.ATOMS, 3))
    places[:, 0] = np.linspace(-3.9, 3.9, sim.ATOMS)
    places[:, 1] = np.where(np.arange(sim.ATOMS) % 2, 2.0, -2.0)
    places[-1] = [sim.BOX / 2 - 1e-4, 0, 3]
    speeds = np.zeros_like(places)
    speeds[-1, 0] = 0.5
    pull, _ = sim.forces(places)
    places, speeds, *_ = sim.advance(places, speeds, pull)
    assert places[-1, 0] < sim.BOX / 2
    assert speeds[-1, 0] == pytest.approx(-0.5, abs=0.01)


def test_the_thermostat_reaches_its_target():
    _, speeds = warm()
    rng = np.random.default_rng(4)
    heat = []
    for step in range(20000):
        speeds = sim.rescale(speeds, 80, rng)
        if step > 2000:
            heat.append(2 * sim.kinetic(speeds) / (3 * sim.ATOMS - 3))
    assert np.mean(heat) == pytest.approx(80, rel=0.03)


def test_the_droplet_counts_only_touching_atoms():
    places = sim.crystal()
    assert sim.droplet(places) == sim.ATOMS
    places[:3] += [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
    assert sim.droplet(places) == sim.ATOMS - 3

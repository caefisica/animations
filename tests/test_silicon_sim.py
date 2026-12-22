import numpy as np
import pytest

from animations import silicon_sim as sim
from animations.bands_sim import SILICON, bands


def test_charge_peaks_halfway_between_neighbours():
    density = sim.charge()
    middle = sim.GRID // 8
    assert density.max() == pytest.approx(density[middle, middle, middle], rel=0.01)
    assert density.max() == pytest.approx(3.34, abs=0.02)


def test_charge_has_the_mirrors_and_turns_of_the_crystal():
    density = sim.charge()
    np.testing.assert_allclose(density, density.transpose(1, 2, 0), atol=1e-8)
    np.testing.assert_allclose(density, density.transpose(1, 0, 2), atol=1e-8)
    half = sim.GRID // 2
    np.testing.assert_allclose(density, np.roll(density, half, (0, 1)), atol=1e-8)


def test_cut_passes_through_atoms_and_bonds():
    plane, eighth = sim.cut(), sim.GRID // 8
    assert plane[0, 0] == pytest.approx(sim.charge().max(), rel=0.01)
    assert plane[eighth, eighth] == pytest.approx(sim.charge()[0, 0, 0], rel=0.2)
    assert plane[eighth, eighth] < 1


def test_each_inner_atom_has_four_bonds():
    cell = sim.cell()
    assert (len(cell["atoms"]), len(cell["bonds"]), len(cell["edges"])) == (18, 16, 12)
    _, bonds = np.unique(cell["bonds"][:, 0], axis=0, return_counts=True)
    assert bonds.tolist() == [4] * 4


def test_u_and_k_have_the_same_energies():
    found = bands(np.array([(1, 0.25, 0.25), (0.75, 0.75, 0)]), SILICON, 6)
    np.testing.assert_allclose(found[0], found[1], atol=0.05)

import numpy as np
import pytest

from animations import bands_sim
from animations.bands_sim import ALUMINIUM, EMPTY, SILICON, bands

GAMMA = np.zeros((1, 3))


def test_silicon_has_an_indirect_gap_near_x():
    width, share = bands_sim.gap(SILICON, filled=4)
    assert width == pytest.approx(0.8, abs=0.05)
    assert share == pytest.approx(0.85, abs=0.03)


def test_empty_lattice_fills_like_free_electrons():
    density = 3 * 4 / EMPTY.side**3  # three electrons each, four atoms a cell
    free = 3.80998 * (3 * np.pi**2 * density) ** (2 / 3)  # hbar^2 / 2m in eV A^2
    assert bands_sim.fermi_energy(EMPTY, electrons=3) == pytest.approx(free, abs=0.05)


def test_aluminium_stays_close_to_free_electrons():
    fermi = bands_sim.fermi_energy(ALUMINIUM, electrons=3)
    assert fermi == pytest.approx(bands_sim.fermi_energy(EMPTY, electrons=3), abs=0.1)


@pytest.mark.parametrize("crystal", [ALUMINIUM, SILICON])
def test_axes_of_the_cubic_crystal_are_equivalent(crystal):
    along_x, along_z = np.array([[0.4, 0.1, 0]]), np.array([[0, 0.1, 0.4]])
    assert bands(along_x, crystal, 8) == pytest.approx(bands(along_z, crystal, 8))


def test_valence_top_of_silicon_is_threefold():
    top = bands(GAMMA, SILICON, 4)[0, 1:]
    assert np.ptp(top) < 1e-6

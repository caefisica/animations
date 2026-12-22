import numpy as np
import pytest

from animations import dos_sim as sim
from animations.bands_sim import ALUMINIUM, EMPTY, SILICON


def test_filled_valence_holds_eight_electrons():
    energies = np.linspace(-15, 0.4, 800)
    held = np.trapezoid(sim.density(energies, SILICON, 12), energies)
    assert held == pytest.approx(8, abs=0.02)


def test_empty_lattice_has_the_density_of_free_electrons():
    energies = np.linspace(6, 11, 60)
    found = sim.density(energies, EMPTY, sim.FINE).mean()
    assert found == pytest.approx(sim.free_density(energies, 3, EMPTY).mean(), rel=0.02)


def test_free_density_holds_its_electrons():
    energies = np.linspace(0, sim.free_fermi(3, ALUMINIUM), 4000)
    held = np.trapezoid(sim.free_density(energies, 3, ALUMINIUM), energies)
    assert held == pytest.approx(3, abs=1e-3)


def test_masses_of_silicon_are_near_the_measured_ones():
    along, across = sim.masses()
    assert along == pytest.approx(0.92, abs=0.06)
    assert across == pytest.approx(0.19, abs=0.02)


def test_carriers_follow_half_the_gap():
    cold, hot = sim.carriers(300), sim.carriers(330)
    slope = np.log(hot / cold) / (1 / 300 - 1 / 330) * sim.BOLTZMANN
    # Half of the 0.82 eV gap, plus the 3/2 kT of the band edges.
    assert slope == pytest.approx(0.41 + 1.5 * sim.BOLTZMANN * 315, abs=0.02)

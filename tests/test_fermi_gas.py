import numpy as np
import pytest

from animations import fermi_gas


def test_a_cold_gas_follows_sommerfeld():
    t = 0.02
    correction = 1 - np.pi**2 / 12 * t**2
    assert fermi_gas.chemical_potential(t) == pytest.approx(correction, rel=1e-5)
    assert fermi_gas.heat_capacity(t) == pytest.approx(np.pi**2 / 2 * t, rel=0.01)


def test_a_hot_gas_is_classical():
    assert fermi_gas.heat_capacity(20) == pytest.approx(1.5, rel=0.01)


@pytest.mark.parametrize("t", [0.01, 0.2, 1.0])
def test_the_number_of_particles_does_not_change(t):
    energy = np.linspace(0, 1 + 40 * t, 400_001)
    held = np.sqrt(energy) * fermi_gas.occupation(energy, t)
    assert np.trapezoid(held, energy) == pytest.approx(2 / 3, rel=1e-4)

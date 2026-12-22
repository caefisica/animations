import numpy as np
import pytest

from animations import dft_sim

RADII = np.geomspace(1e-5, 39, 6000)

# NIST, atomic reference data for electronic structure calculations, LDA.
NIST = {
    "H": -0.445671,
    "He": -2.834836,
    "Be": -14.447209,
    "Ne": -128.233481,
    "Ar": -525.946195,
}


@pytest.mark.parametrize("name", NIST)
def test_energy_agrees_with_the_reference(name):
    # NIST fits the correlation of the electron gas with another formula.
    assert dft_sim.solve(name).energy == pytest.approx(NIST[name], abs=0.01)


@pytest.mark.parametrize("name", NIST)
def test_charge_holds_every_electron(name):
    charge = dft_sim.between(dft_sim.solve(name).charge, RADII)
    electrons = dft_sim.SHELLS[name][0]
    assert np.trapezoid(charge, RADII) == pytest.approx(electrons, rel=1e-3)


@pytest.mark.parametrize(
    ("name", "shells"), [("He", 1), ("Be", 2), ("Ne", 2), ("Ar", 3)]
)
def test_charge_has_one_hump_for_each_shell(name, shells):
    charge = dft_sim.between(dft_sim.solve(name).charge, np.geomspace(0.01, 6, 700))
    slope = np.sign(np.diff(charge))
    assert np.count_nonzero((slope[:-1] > 0) & (slope[1:] <= 0)) == shells

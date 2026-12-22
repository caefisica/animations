import numpy as np
import pytest

from animations import periodic_sim as sim


def test_without_a_potential_the_electron_is_free(monkeypatch):
    monkeypatch.setattr(sim, "FORM", {1: 0.0})
    k = np.linspace(-2.9, 2.9, 30)
    assert sim.extended(k) == pytest.approx(sim.free(k))


def test_a_weak_potential_opens_a_gap_of_twice_its_component(monkeypatch):
    monkeypatch.setattr(sim, "FORM", {1: -0.001})
    assert sim.gap() == pytest.approx(2 * 0.001 * sim.HARTREE, rel=1e-3)


def test_the_bands_solve_the_schrodinger_equation_on_a_grid():
    count = 800
    x = np.arange(count) / count
    step = sim.LATTICE / count
    hamiltonian = np.diag(1 / step**2 + sim.potential(x)).astype(complex)
    for at in range(count):
        phase = np.exp(1j * np.pi * 0.6) if at == count - 1 else 1
        hamiltonian[at, (at + 1) % count] = -phase / (2 * step**2)
        hamiltonian[(at + 1) % count, at] = -np.conj(phase) / (2 * step**2)
    expected = np.linalg.eigvalsh(hamiltonian)[:3] * sim.HARTREE
    assert sim.bands(np.array([0.6]))[0, :3] == pytest.approx(expected, abs=2e-3)


def test_the_lower_wave_sits_on_the_ions_and_the_upper_one_between_them():
    x = np.arange(200) / 200
    lower, upper = (sim.edge_density(x, band) for band in (0, 1))
    assert lower.mean() == pytest.approx(1)
    assert upper.mean() == pytest.approx(1)
    assert np.argmax(lower) == 0 and lower[100] == pytest.approx(0, abs=1e-9)
    assert np.argmax(upper) == 100 and upper[0] == pytest.approx(0, abs=1e-9)

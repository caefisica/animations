import numpy as np

from animations import argon_sim as sim


def test_maxwell_is_normalised_and_peaks_at_sqrt_two_thirds():
    s = np.linspace(0, 6, 6001)
    f = sim.maxwell(s)
    assert abs(np.trapezoid(f, s) - 1) < 1e-3
    assert abs(s[f.argmax()] - np.sqrt(2 / 3)) < 2e-3
    assert abs(np.trapezoid(f * s**2, s) - 1) < 1e-3


def test_random_steps_have_zero_non_gaussian_parameter():
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(size=(40, 4000, 3)), axis=0)
    assert abs(sim.non_gaussian(path, np.array([1, 5]))).max() < 0.02


def test_run_conserves_energy_and_holds_temperature():
    rng = np.random.default_rng(1)
    pos = sim.fcc()
    vel = rng.normal(0, np.sqrt(sim.TEMPERATURE), (sim.N, 3))
    vel -= vel.mean(0)
    for _ in range(40):
        pos, vel, _, _ = sim.advance(pos, vel, 10, False)
        vel *= np.sqrt(sim.TEMPERATURE * 3 * (sim.N - 1) / (2 * sim.kinetic(vel)))
    pos, vel, path, energy = sim.advance(pos, vel, 60, True)
    assert path.shape == (60, sim.N, 3)
    assert np.ptp(energy) / abs(energy.mean()) < 5e-3
    t = 2 * sim.kinetic(vel) / (3 * (sim.N - 1))
    assert abs(t - sim.TEMPERATURE) / sim.TEMPERATURE < 0.15

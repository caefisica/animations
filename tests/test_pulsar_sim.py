import numpy as np

from animations import pulsar_sim as sim


def test_field_repeats_each_period():
    rho = np.array([1.2, 2.0, 2.7])
    phi = np.array([0.3, 1.9, -2.2])
    assert np.allclose(sim.strain(rho, phi, 0.2), sim.strain(rho, phi, 1.2))


def test_wave_travels_one_period_per_wavelength():
    # The pattern at distance rho + 1 and time t + 1 equals the one at rho, t.
    rho, phi = np.array([1.5]), np.array([0.7])
    assert np.allclose(sim.strain(rho, phi, 0.4), sim.strain(rho + 1, phi, 1.4))


def test_wavelength_is_55_9_au():
    assert abs(sim.wavelength_au() - 55.9) < 0.1


def test_height_field_is_bounded_and_flat_at_the_binary():
    x, y, field = sim.height_field(201, 0.3)
    assert np.isfinite(field).all()
    assert np.abs(field).max() <= 1.0
    assert (field[np.hypot(x, y) < 0.5] == 0).all()

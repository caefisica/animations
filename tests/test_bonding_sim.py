import numpy as np
import pytest

from animations import bonding_sim as sim


def test_sums_over_spheres_start_with_the_known_shells():
    radii, sums = sim.by_spheres(8)
    assert radii[:3] == pytest.approx(np.sqrt([1, 2, 3]))
    # 6 chlorines, 12 sodiums and 8 chlorines.
    shells = np.cumsum([6, -12 / np.sqrt(2), 8 / np.sqrt(3)])
    assert sums[:3] == pytest.approx(shells)


def test_sums_over_spheres_do_not_settle_but_cubes_do():
    _, sums = sim.by_spheres(8)
    assert np.ptp(sums[-10:]) > 5
    errors = [abs(sim.by_cubes(n) - sim.MADELUNG) for n in range(2, 9)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-4


def test_salt_is_near_its_measured_energy():
    assert sim.salt_energy() == pytest.approx(-7.91, abs=0.005)


def test_london_gives_the_order_of_the_argon_attraction():
    c6 = sim.london(sim.ARGON_POLARIZABILITY, sim.ARGON_IONIZATION)
    assert c6 == pytest.approx(53, abs=0.5)


def test_lattice_sums_match_the_published_ones():
    # Ashcroft and Mermin, table 20.2.
    assert (sim.A6, sim.A12) == pytest.approx((14.45, 12.13), abs=0.005)


def test_argon_rests_at_the_minimum():
    distance, energy = sim.argon_minimum()
    around = np.linspace(3.2, 6.5, 20001)
    assert around[sim.argon(around).argmin()] == pytest.approx(distance, abs=2e-4)
    assert distance / sim.ARGON_SIZE == pytest.approx(1.09, abs=0.001)
    assert energy / sim.ARGON_DEPTH == pytest.approx(-8.61, abs=0.005)

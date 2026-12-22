import numpy as np
import pytest

from animations import heteronuclear_sim as sim


def test_covalency_and_polarity_share_one_circle() -> None:
    x = np.linspace(0, 6, 50)
    assert sim.covalency(x) ** 2 + sim.polarity(x) ** 2 == pytest.approx(1)


def test_share_is_the_ground_state_of_two_levels() -> None:
    for x in (0, 0.54, 3):
        state = np.linalg.eigh([[x, -1], [-1, -x]])[1][:, 0]
        assert sim.share(x) == pytest.approx(state[1] ** 2)


def test_hydride_binds_near_the_measured_distance() -> None:
    near = np.arange(0.76, 0.86, 0.01)
    energies = [sim.hydride(float(distance)) for distance in near]
    assert near[np.argmin(energies)] == pytest.approx(0.81, abs=0.006)
    assert min(energies) == pytest.approx(-1.90, abs=0.01)


def test_hydride_electrons_lean_to_the_helium() -> None:
    assert sim.populations() == pytest.approx((1.53, 0.47), abs=0.005)
    assert sim.asymmetry() == pytest.approx(0.54, abs=0.005)


def test_two_heliums_only_repel() -> None:
    energies = [sim.pair(distance) for distance in (1.0, 1.5, 2.0, 3.0)]
    assert energies == sorted(energies, reverse=True)
    assert energies[-1] > 0
    assert energies[0] == pytest.approx(4.97, abs=0.05)

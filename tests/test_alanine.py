from itertools import pairwise

import numpy as np
import pytest

from animations import alanine, alanine_data


@pytest.fixture
def scan(monkeypatch, tmp_path):
    """Two wells on a line, 10 kJ/mol deep, with a pass halfway."""
    turns = np.radians(np.arange(-180, 180, alanine_data.STEP))
    phi, psi = np.meshgrid(turns, turns, indexing="ij")
    energy = 5 * (1 + np.cos(2 * phi)) + 20 * (1 - np.cos(psi))
    np.savez(tmp_path / "scan.npz", energy=energy, sites=energy, names=["ALA.CA"])
    monkeypatch.setattr(alanine_data, "DATA", tmp_path)
    monkeypatch.setattr(alanine_data, "GUESSES", ((-80, 5), (80, 5), (100, -5)))
    kept = [f for f in vars(alanine_data).values() if hasattr(f, "cache_clear")]
    for function in kept:
        function.cache_clear()
    yield energy
    for function in kept:
        function.cache_clear()


def test_surface_keeps_the_scan_and_its_period(scan):
    turns = np.arange(-180, 180, alanine_data.STEP)
    at = np.stack(np.meshgrid(turns, turns, indexing="ij"), -1)
    assert alanine_data.energy(at) == pytest.approx(scan, abs=1e-9)
    assert alanine_data.energy(at + 360) == pytest.approx(scan, abs=1e-9)


def test_path_joins_two_wells_over_the_lowest_pass(scan):
    left, right, _ = alanine_data.wells()
    assert left.at == pytest.approx((-90, 0), abs=0.05)
    assert right.at == pytest.approx((90, 0), abs=0.05)
    route = alanine_data.path()
    assert route.along[-1] == pytest.approx(180, abs=0.2)
    assert route.energy.max() == pytest.approx(10, abs=0.01)


def test_wait_grows_with_the_barrier():
    # kT/h is 6.25 per ps at 300 K, and each RT ln 10 costs a factor of ten.
    assert alanine_data.wait(0) == pytest.approx(1.6e-4, rel=0.01)
    ten = alanine_data.GAS * alanine_data.KELVIN * np.log(10)
    assert alanine_data.wait(ten) == pytest.approx(10 * alanine_data.wait(0))


def test_scenes_follow_each_other(scan):
    assert all(a[1] == b[0] for a, b in pairwise(alanine.SCENES))
    # The dot does not jump where one stretch of the film hands over to the next.
    joints = (*alanine.ACROSS, alanine.SWEEP_PSI[1], alanine.ROUTE[0])
    for frame in joints:
        before, after = (np.array(alanine.now(f)) for f in (frame - 1, frame))
        away = (after - before + 180) % 360 - 180
        assert np.abs(away).max() < 3

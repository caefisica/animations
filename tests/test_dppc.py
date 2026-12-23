import numpy as np
import pytest

from animations.dppc_data import aimed, way
from animations.dppc_sim import BEADS, COLD, HOT, LIPIDS, WATERS, lipids, water


def test_the_bath_cools_and_heats_back():
    assert aimed(np.array([0, 5, 10, 15, 20]), 10).tolist() == [
        HOT,
        (HOT + COLD) / 2,
        COLD,
        (HOT + COLD) / 2,
        HOT,
    ]


def test_heat_capacity_is_the_slope_of_the_enthalpy_and_peaks_at_the_step():
    kelvin = np.linspace(COLD, HOT, 3001)
    melted = 1 / (1 + np.exp(-(kelvin - 312)))
    ramp = way(kelvin, 0.47 + 0.14 * melted, LIPIDS * (1.5 * kelvin + 30 * melted))
    assert ramp.peak == 312
    assert ramp.heat[0] == pytest.approx(1.5, abs=0.01)
    assert ramp.area[0] == pytest.approx(0.47, abs=0.001)


def test_no_bead_starts_on_top_of_another():
    tall = 13.0
    beads = lipids(tall).reshape(-1, 3)
    wet = water(tall, np.random.default_rng(1))
    assert len(beads) == LIPIDS * len(BEADS) and len(wet) == WATERS
    every = np.concatenate([beads, wet])
    for index, bead in enumerate(every[:-1]):
        assert np.linalg.norm(every[index + 1 :] - bead, axis=1).min() > 0.2

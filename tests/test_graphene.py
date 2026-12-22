"""The gap at K, and what a path that misses K adds to it."""

import numpy as np
import pytest

from animations.graphene_data import cone, corrected


@pytest.mark.parametrize("gap", [0.0, 20.0, 50.0])
def test_the_fit_and_the_correction_recover_the_gap_of_a_dirac_cone(gap):
    away = np.linspace(0.001, 0.019, 9)  # 1/Å
    slope = 13_000.0  # meV Å
    square, fitted, agreement = cone(away, np.hypot(gap, slope * away))
    assert square == pytest.approx(gap**2, abs=1e-6)
    assert fitted == pytest.approx(slope)
    assert agreement == pytest.approx(1)

    missed = slope * 0.0017
    assert corrected(np.hypot(gap, missed), missed) == pytest.approx(gap, abs=1e-6)


def test_a_gap_smaller_than_the_artefact_is_none():
    assert corrected(18.5, 18.6) == 0

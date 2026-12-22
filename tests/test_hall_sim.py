import numpy as np
import pytest

from animations import metals
from animations.hall_sim import simulate

DRIFT, B = 0.35, 0.62


@pytest.fixture(scope="module")
def run():
    return simulate(
        n=8000,
        steps=1600,
        dt=0.025,
        drift=DRIFT,
        b=B,
        b_on_at=10,
        half_bar=np.array([3.0, 1.5, 0.5]),
    )


def test_there_is_no_hall_field_before_the_magnet(run):
    assert np.abs(run.hall_field[:400]).max() < 0.05


def test_the_hall_field_balances_the_magnetic_push(run):
    assert run.hall_field[800:].mean() == pytest.approx(DRIFT * B, rel=0.05)


def test_the_sideways_current_dies_out(run):
    assert run.sideways[400:480].mean() > 0.05
    assert run.sideways[800:].mean() == pytest.approx(0, abs=0.005)


def test_carriers_stay_inside_the_bar(run):
    assert np.all(np.abs(run.positions) <= [3.0, 1.5, 0.5])


def test_copper_hall_coefficient():
    value = metals.hall_coefficient(metals.COPPER_DENSITY)
    assert value == pytest.approx(-7.4e-11, rel=0.01)

import pytest

from animations import metals
from animations.hall_sim import simulate

FPS = 30


def run():
    return simulate(
        n=600,
        frames=16 * FPS,
        dt=1 / FPS,
        tau=0.6,
        accel=1.0,
        b=-2.0,
        thermal=1.0,
        seed=4,
        b_on_at=2.0,
        flip_at=9.0,
    )


def test_no_hall_field_before_the_magnet_turns_on():
    assert run().hall_field[: 2 * FPS].max() == 0


def test_hall_field_settles_at_minus_b_drift_for_electrons():
    assert run().hall_field[int(8.9 * FPS)] == pytest.approx(-1.0, abs=0.2)


def test_holes_reverse_the_hall_field():
    assert run().hall_field[-1] == pytest.approx(0.85, abs=0.2)


def test_copper_hall_coefficient():
    value = metals.hall_coefficient(metals.COPPER_DENSITY)
    assert value == pytest.approx(-7.4e-11, rel=0.01)

import numpy as np
import pytest

from animations import electron_gas_view as view


def test_filled_states_fill_the_fermi_sphere_in_energy_order():
    lengths = np.linalg.norm(view.STATES, axis=1)
    filled = view.STATES[lengths <= view.FERMI_RADIUS]
    sphere = 4 / 3 * np.pi * view.FERMI_RADIUS**3
    assert len(filled) == pytest.approx(sphere, rel=0.1)
    by_time = np.argsort(view.fill_time(filled), kind="stable")
    assert np.all(np.diff(np.linalg.norm(filled[by_time], axis=1)) >= 0)


def test_a_near_ball_hides_a_far_one():
    canvas = view.Canvas(view.Camera(0, 100, 958), 2)
    canvas.ball(np.array([0, 0, 1.0]), 0.2, view.ELECTRON)
    canvas.ball(np.array([0, 0, -1.0]), 0.2, view.FIELD)
    red, _, blue = canvas.strip()[958 - view.TOP, 540]
    assert red > blue

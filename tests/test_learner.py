import numpy as np
import pytest

from animations import alanine_data, learner, learner_data


@pytest.fixture
def map_of_two_wells(monkeypatch):
    """Two wells, 10 kJ/mol deep, and a network that adds 5 kJ/mol off the first one."""
    turns = np.radians(np.arange(-180, 180, alanine_data.STEP))
    phi, psi = np.meshgrid(turns, turns, indexing="ij")
    level = 5 * (1 + np.cos(2 * phi)) + 20 * (1 - np.cos(psi)) + 1e-6 * phi
    seen = (phi < 0) & (np.abs(psi) < 1)
    wells = [
        alanine_data.Well("", np.array(at), 0.0) for at in ((-90, 0), (-90, 0), (90, 0))
    ]
    monkeypatch.setattr(learner_data, "truth", lambda: level)
    monkeypatch.setattr(
        learner_data,
        "answers",
        lambda: {"seen": seen, "exams": (level + 5 * ~seen)[None]},
    )
    monkeypatch.setattr(alanine_data, "wells", lambda: wells)
    learner_data.wall.cache_clear()
    yield
    learner_data.wall.cache_clear()


def test_errors_are_split_by_where_the_molecule_went(map_of_two_wells):
    assert learner_data.misses() == pytest.approx((0, 5))


def test_a_higher_wall_makes_the_crossing_slower(map_of_two_wells):
    row, column = learner_data.wall()
    assert (row % 36, column) == (0, 36)  # φ = 0 or 180, ψ = 0
    thermal = alanine_data.GAS * alanine_data.KELVIN
    seen = learner_data.seen()[row, column]
    assert learner_data.slowing() == pytest.approx(1 if seen else np.exp(5 / thermal))


def test_camera_travels_without_jumps():
    x, y, wide = learner.track().T
    pages = np.hypot(np.diff(x), np.diff(y)) / np.exp(wide[1:])
    climb = learner.CLIMB[0][0] - 10
    assert pages[:climb].max() < 60  # pixels a frame, on a page of 1920
    assert pages[climb:].max() < 500

import numpy as np
import pytest

from animations.c2 import drawn
from animations.c2_data import apart, flutter, overall


def test_flutter_ignores_a_turn_of_the_whole_and_finds_the_loose_atom() -> None:
    rng = np.random.default_rng(0)
    still = rng.normal(scale=10, size=(40, 3))
    on = np.arange(40) > 0
    frames = []
    for step in range(200):
        angle = step / 50
        cos, sin = np.cos(angle), np.sin(angle)
        turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        places = still.copy()
        places[0, 2] += 3 * (-1) ** step
        frames.append(places @ turn + step)
    rmsf = flutter(np.array(frames), on)
    assert rmsf[0] == pytest.approx(3, abs=1e-6)
    assert np.allclose(rmsf[1:], 0, atol=1e-6)


def test_overall_is_a_root_mean_square() -> None:
    assert overall(np.array([[3.0, 4.0]])) == pytest.approx([12.5**0.5])


def test_apart_counts_standard_errors_of_the_difference() -> None:
    runs = np.array([[3.0, 4, 5], [1, 2, 3]])
    assert apart(runs) == pytest.approx([0, 2 / (2 / 3) ** 0.5])


def test_a_line_ends_between_two_points() -> None:
    line = np.array([[0.0, 0], [10, 20], [20, 0]])
    assert np.allclose(drawn(line, 0.75)[-1], [15, 10])
    assert np.allclose(drawn(line, 1)[-1], line[-1])

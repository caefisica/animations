import numpy as np
import pytest

from animations import dla_sim


def test_aggregate_is_one_connected_piece_of_distinct_sites():
    sites = [tuple(site) for site in dla_sim.grow(400, seed=2).tolist()]
    assert len(set(sites)) == 400
    for i, (x, y) in enumerate(sites[1:], start=1):
        before = set(sites[:i])
        assert before & {(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)}


def test_dimension_of_a_line_and_of_a_filled_square():
    line = np.array([(x, 0) for x in range(-300, 301)])
    grid = np.mgrid[-150:151, -150:151].reshape(2, -1).T
    assert dla_sim.dimension(line, 10, 140)[0] == pytest.approx(1, abs=0.03)
    assert dla_sim.dimension(grid, 10, 140)[0] == pytest.approx(2, abs=0.03)


def test_jumps_kill_as_often_as_steps():
    death, radius = 0.002, 12
    rng = np.random.default_rng(0)
    at, alive = np.zeros((20000, 2)), np.ones(20000, bool)
    inside = alive.copy()
    while inside.any():
        alive[inside] &= rng.random(inside.sum()) > death
        inside &= alive
        at[inside] += dla_sim.MOVES[rng.integers(4, size=inside.sum())]
        inside &= np.hypot(*at.T) < radius
    assert alive.mean() == pytest.approx(dla_sim.survival(radius, death), abs=0.03)


def test_short_lives_leave_the_inside_empty():
    long = dla_sim.grow(400, seed=1, circle=60)
    short = dla_sim.grow(400, seed=1, circle=60, life=20)
    assert np.hypot(*short.T).max() > 1.2 * np.hypot(*long.T).max()

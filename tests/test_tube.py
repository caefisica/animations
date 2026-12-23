import numpy as np

from animations.tube_data import Run, passage, turns, within
from animations.tube_film import frame_of
from animations.tube_sim import LONG, LOOK, SHORT


def test_tube_is_a_closed_net_of_carbon():
    for cells in (SHORT, LONG):
        carbons, pairs = frame_of(cells)
        bonds = np.bincount(pairs.ravel(), minlength=len(carbons))
        assert len(carbons) == 24 * cells
        assert set(bonds) == {2, 3}
        assert (bonds == 2).sum() == 24, "only the two rims miss a neighbour"


def test_a_turn_needs_the_row_to_settle_the_other_way():
    slant = np.concatenate(
        [np.full(50, 0.85), np.full(5, 0.1), np.full(50, 0.8), np.full(4, -0.2)]
        + [np.full(60, -0.85), np.full(9, np.nan), np.full(40, 0.85)]
    )
    assert turns(slant).tolist() == [105, 178]


def test_passage_counts_the_empty_time_and_the_crossings():
    inside = np.array([5, 5, 0, 0, 6, 4, 0, 4])
    crossed = np.array([0, 1, 0, 0, 0, 1, 0, 0])
    blank = np.empty(0)
    told = passage(Run(blank, blank, blank, inside, blank, crossed, 0.0))
    assert told.row == 3
    assert told.empty == 0.375
    assert np.isclose(told.rate, 2 / (8 * LOOK / 1000))


def test_only_molecules_between_the_mouths_are_inside():
    oxygens = np.array([[0, 0, 0], [0.1, 0, 0.6], [0, 0, 0.8], [0.6, 0, 0]])
    water = np.repeat(oxygens[:, None], 3, axis=1)
    assert within(water, 0.7).tolist() == [True, True, False, False]

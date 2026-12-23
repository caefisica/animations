import numpy as np

from animations.salt_data import NEAR, SODIUM, attached, kinds, touching
from animations.salt_sim import crystal


def test_each_kind_of_site_has_its_own_number_of_neighbours():
    places, sodium = crystal()
    far = np.linalg.norm(places[:, None] - places[None], axis=-1)
    unlike = sodium[:, None] != sodium[None]
    beside = ((far < NEAR) & unlike).sum(1)
    assert np.bincount(kinds()).tolist() == [8, 48, 96, 64]
    assert beside.tolist() == (kinds() + 3).tolist()


def test_an_ion_out_of_reach_no_longer_belongs_to_the_crystal():
    paths = np.repeat(crystal()[0][None], 2, axis=0)
    corner = int(np.flatnonzero(kinds() == 0)[0])
    paths[1, corner] *= 1.5
    boxes = np.full((2, 3), 6.65)
    inner = int(np.flatnonzero(kinds()[SODIUM] == 3)[0])
    joined = attached(touching(paths, boxes), inner)
    assert joined[0].all()
    assert np.flatnonzero(~joined[1]).tolist() == [corner]

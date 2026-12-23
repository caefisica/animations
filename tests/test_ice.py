import numpy as np
import pytest

from animations.ice import lattice
from animations.ice_growth import DENSITY, MOLECULES, SPACING, speed
from animations.ice_order import CUBIC, HEXAGONAL, LIQUID, classify
from animations.ice_sim import crystal


@pytest.fixture(scope="module")
def ice():
    sites, box = crystal(np.random.default_rng(3))
    return sites[:, 0], np.asarray(box)


def test_every_molecule_of_the_crystal_is_hexagonal_ice(ice):
    assert (classify(*ice) == HEXAGONAL).all()


def test_warm_crystal_stays_ice_and_random_points_are_liquid(ice):
    sites, box = ice
    rng = np.random.default_rng(1)
    warm = classify(sites + rng.normal(0, 0.01, sites.shape), box)
    assert (warm == HEXAGONAL).mean() > 0.95
    loose = classify(rng.uniform(0, box, sites.shape), box)
    assert (loose == LIQUID).mean() > 0.95


def test_diamond_lattice_is_cubic_ice():
    corners = np.array([(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0)])
    cell = np.concatenate([corners, corners + 1]) / 4
    steps = np.stack(np.meshgrid(*3 * [np.arange(4)], indexing="ij"), -1).reshape(-1, 3)
    edge = 0.637  # nm, puts neighbours 0.276 nm apart
    sites = (cell[None] + steps[:, None]).reshape(-1, 3) * edge
    assert (classify(sites, np.full(3, 4 * edge)) == CUBIC).all()


def test_speed_of_two_fronts():
    area, front = 14.5, 0.8  # nm², Å/ns
    time = SPACING * np.arange(1001)
    ice = np.minimum(2400 + 2 * front / 10 * DENSITY * area * time, 0.95 * MOLECULES)
    assert speed(ice, area, DENSITY) == pytest.approx(front)


def test_sketch_obeys_the_ice_rules():
    sites, bonds, _ = lattice()
    given, taken = (np.bincount(end, minlength=len(sites)) for end in bonds.T)
    assert given.max() <= 2 and taken.max() <= 2

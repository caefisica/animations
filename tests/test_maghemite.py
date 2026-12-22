import numpy as np

from animations.maghemite_sim import CORNER, block, bonds, particle, window


def test_the_particle_has_the_published_count_of_each_site() -> None:
    sites, tetrahedral = particle()
    assert len(window()[0]) == 3000
    assert (tetrahedral.sum(), (~tetrahedral).sum()) == (406, 933)
    assert (sites >= CORNER - 0.01).all()
    assert (sites <= CORNER + 5.01).all()


def test_each_cation_has_the_neighbours_of_a_spinel() -> None:
    sites, tetrahedral = block(3)
    groups = bonds(sites, tetrahedral, 3)
    assert sum(len(chosen) for chosen, _, _ in groups) == len(sites)
    for chosen, table, _ in groups:
        around = tetrahedral[table]
        # An A site has 4 A and 12 B neighbours; a B site has 6 A and 6 B.
        expected = 4 if tetrahedral[chosen[0]] else 6
        assert table.shape[1] == (16 if tetrahedral[chosen[0]] else 12)
        assert (around.sum(axis=1) == expected).all()
        # No two spins that turn at once may touch.
        assert not np.isin(table, chosen).any()

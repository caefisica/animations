import numpy as np

from animations.lipase_data import SLICE, Atoms, calm, crowd, sliced, structure


def test_a_structure_keeps_residue_names_of_four_letters(tmp_path):
    path = tmp_path / "start.pdb"
    path.write_text(
        "REMARK  made for this test\n"
        "ATOM      1  N   GLU    13     -20.149 -10.620 -64.894"
        "  1.00  0.00      PROA N\n"
        "ATOM  11198  C3  SAPI  537     -27.314 -56.770  17.384"
        "  1.00  0.00      MEMB C\n"
    )
    atoms = structure(path)
    assert list(atoms.kinds) == ["GLU", "SAPI"]
    assert list(atoms.residues) == [13, 537]
    assert list(atoms.segments) == ["PROA", "MEMB"]
    assert np.allclose(atoms.places[1], [-27.314, -56.77, 17.384])


def test_a_lipid_is_kept_whole_or_left_out():
    inside, outside = np.mean(SLICE), SLICE[0] - 3
    y = [inside, SLICE[1] + 1, outside, inside - 1]
    lipids = Atoms(
        names=np.array(["C1", "C2", "C1", "C2"]),
        kinds=np.array(["POPC", "POPC", "SAPI", "SAPI"]),
        residues=np.array([1, 1, 1, 1]),
        segments=np.array(["MEMB"] * 4),
        places=np.stack([np.zeros(4), y, np.zeros(4)], -1),
    )
    lipids.places[2, 1] = SLICE[0] - 40
    assert list(sliced(lipids)) == [True, True, False, False]


def test_crowd_gives_the_same_in_blocks():
    places = np.random.default_rng(2).uniform(0, 30, (50, 3))
    assert np.array_equal(crowd(places, block=7), crowd(places, block=50))
    assert list(crowd(np.array([[0.0, 0, 0], [5, 0, 0], [15, 0, 0]]))) == [1, 2, 1]


def test_calm_keeps_the_ends_and_steady_motion():
    steady = np.arange(20.0)[:, None, None] * np.ones((1, 2, 3))
    assert np.allclose(calm(steady, 4), steady)
    shaken = steady + np.random.default_rng(3).normal(size=steady.shape)
    assert np.allclose(calm(shaken, 4)[[0, -1]], shaken[[0, -1]])

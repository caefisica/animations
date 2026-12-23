import numpy as np
import pytest

from animations.membrane_data import CALM, FRAMES, FRONT, Membrane, calm

BOX = np.array([80.0, 60.0, 90.0])  # Å


@pytest.fixture
def membrane(tmp_path):
    """Two chains of one atom and one lipid, all adrift across the edges."""
    names = np.array(["CA", "CA", "P", "C218", "C316", "H1"])
    lipid = np.array([False, False, True, True, True, True])
    start = np.array([[0, 0, 0], [6, 0, 0], *[[30, 10, z] for z in (18, 8, 6, 19)]])
    drift = np.linspace(0, 50, FRAMES + 1)[:, None, None] * [1, 0, 0]
    places = start + drift
    places[:, 1] += (BOX[0], 0, 0)  # the second chain comes from the next box
    path = tmp_path / "made.npz"
    np.savez(
        path,
        places=np.round(100 * places).astype(np.int32),
        boxes=np.tile(BOX / 10, (FRAMES + 1, 1)),
        lipid=lipid,
        residue=np.array([0, 0, 1, 1, 1, 1]),
        name=names,
    )
    return Membrane(path)


def test_the_calmed_path_keeps_a_steady_drift():
    path = 3.0 * np.arange(40.0)[:, None]
    assert np.allclose(calm(path, CALM)[CALM:-CALM], path[CALM:-CALM])


def test_the_channel_stays_whole_at_the_origin(membrane):
    for frame in (0, FRAMES - 1):
        chains = membrane.at(frame)[:2]
        assert np.allclose(chains.mean(0), 0, atol=0.02)
        assert np.linalg.norm(chains[1] - chains[0]) == pytest.approx(6, abs=0.02)


def test_a_lipid_is_never_torn_by_the_edge_of_the_box(membrane):
    lipid = membrane.at(FRAMES // 2)[2:]
    assert np.ptp(lipid[:, 2]) == pytest.approx(13, abs=0.02)
    assert np.ptp(lipid[:, :2], axis=0).max() < 0.02


def test_only_what_lies_behind_the_cut_is_drawn(membrane):
    spots, sizes, tints = membrane.balls(0)
    assert len(spots) == len(sizes) == len(tints) == 5 * 5 * 5
    assert spots[:, 1].min() > -FRONT

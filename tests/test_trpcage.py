import numpy as np
import pytest

from animations.trpcage_data import Run, held, turns
from animations.trpcage_sim import FRAME, JUMP


def run(places, names, residues):
    folds = np.full((len(places), 2), "~")
    return Run(places, folds, np.zeros(len(places)), places[0], names, residues)


def test_turning_and_moving_the_protein_leaves_its_rmsd_at_zero():
    rng = np.random.default_rng(2)
    still = rng.normal(0, 5, (8, 3))
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    path = np.stack([still, still @ turn + 4, 2 * still])
    same = run(path, np.full(8, "CA"), np.arange(8))
    assert same.rmsd[:2] == pytest.approx(0, abs=1e-9)
    assert same.rmsd[2] == pytest.approx(same.size[0])
    moving = still - still.mean(0)
    assert moving @ turn @ turns(moving @ turn, moving) == pytest.approx(moving)


def test_a_backbone_bond_needs_a_short_and_straight_reach():
    names, residues = np.array(["N", "H", "O"]), np.array([5, 5, 1])
    donor, hydrogen = (0, 0, 0), (1, 0, 0)
    angles = np.radians((0, 29, 31))
    ends = [(2.9 * np.cos(a), 2.9 * np.sin(a), 0) for a in angles] + [(3.6, 0, 0)]
    path = np.array([(donor, hydrogen, end) for end in ends], float)
    assert run(path, names, residues).bonds.tolist() == [1, 1, 0, 0]


def test_the_protein_gives_way_when_its_mean_rmsd_passes_the_limit():
    class Late:
        rmsd = np.where(np.arange(8001) * FRAME / 1000 > JUMP + 3, 9.0, 1.0)

    Late.rmsd[2500] = 30  # one stray frame is not the end of it
    assert held(Late) == pytest.approx(3, abs=0.05)

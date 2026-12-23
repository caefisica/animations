import struct

import numpy as np
import pytest

from animations.exon_data import (
    FRAMES,
    SWING,
    Trajectory,
    bend,
    fit,
    played,
    replicas,
    topology,
    wander,
)


def record(content: bytes) -> bytes:
    size = struct.pack("<i", len(content))
    return size + content + size


@pytest.mark.parametrize("cell", [0, 1])
def test_a_trajectory_gives_back_its_frames(tmp_path, cell):
    places = np.random.default_rng(1).normal(size=(4, 5, 3)).astype("<f4")
    head = b"CORD" + struct.pack("<20i", *[0] * 10, cell, *[0] * 9)
    content = record(head) + record(b"title") + record(struct.pack("<i", 5))
    for frame in places:
        content += record(bytes(48)) if cell else b""
        content += b"".join(record(axis.tobytes()) for axis in frame.T)
    path = tmp_path / "run.dcd"
    path.write_bytes(content)
    run = Trajectory(path)
    assert len(run) == 4
    assert np.array_equal(run.frame(2), places[2])


def test_the_topology_numbers_residues_within_each_chain(tmp_path):
    serials = [1, 2, 288, 289, 526, 527, 530, 662, 677, 678]
    rows = [f"{n} {serial} RES CA C 0 12 0" for n, serial in enumerate(serials)]
    path = tmp_path / "top.psf"
    path.write_text(f"PSF\n\n {len(rows)} !NATOM\n" + "\n".join(rows) + "\n")
    top = topology(path)
    chains = ["mg", "exon", "exon", "mtase", "mtase", "zn", "nsp10", "rna", "rna", "mg"]
    assert list(top.parts) == chains
    assert list(top.residues) == [1, 1, 287, 288, 525, 1, 1, 1, 16, 1]


def test_fit_undoes_a_turn_and_a_shift():
    target = np.random.default_rng(2).normal(size=(9, 3))
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = target @ turn + [3, -2, 5]
    assert np.allclose(fit(moved, target, np.arange(4)), target)


def test_bend_is_the_angle_at_the_hinge():
    hinge = np.array([[1.0, 1, 1]])
    assert bend(hinge + [2, 0, 0], hinge, hinge + [0, 3, 0]) == pytest.approx(90)
    assert bend(hinge + [2, 0, 0], hinge, hinge - [5, 0, 0]) == pytest.approx(180)


def test_wander_is_the_spread_about_the_mean_place():
    places = np.zeros((2, 2, 3))
    places[:, 1, 0] = -3, 3
    assert np.allclose(wander(places), [0, 3])


def test_replicas_start_at_the_two_largest_jumps():
    path = np.linspace(0, 1, 60)
    path[20:] += 10
    path[45:] -= 25
    places = np.repeat(path[:, None, None], 3, axis=2)
    assert list(replicas(places)) == [0, 20, 45, 60]


def test_the_last_scene_plays_the_whole_run():
    assert played(SWING) == 0
    assert played(FRAMES - 1) == FRAMES - 1

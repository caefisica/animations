import struct

import numpy as np

from animations.protease_data import calm, crowd, topology, trajectory


def word(text: str) -> bytes:
    size = len(text)
    return struct.pack(">i", size) + text.encode().ljust((size + 3) // 4 * 4, b"\0")


def test_a_trajectory_gives_back_the_places(tmp_path):
    """A record holds the instant and then the places, as Amber writes them."""
    places = np.random.default_rng(1).normal(size=(3, 4, 3)).astype(">f4")
    none = struct.pack(">ii", 0, 0)

    def header(start: int) -> bytes:
        axes = [("frame", 0), ("spatial", 3), ("atom", 4)]
        content = b"CDF\x02" + struct.pack(">iii", 3, 10, len(axes))
        content += b"".join(word(name) + struct.pack(">i", n) for name, n in axes)
        content += struct.pack(">ii", 12, 1) + word("title")
        content += struct.pack(">i", 2) + word("a run")
        content += struct.pack(">ii", 11, 2)
        content += word("time") + struct.pack(">ii", 1, 0) + none
        content += struct.pack(">iiq", 5, 4, start)
        content += word("coordinates") + struct.pack(">iiii", 3, 0, 2, 1) + none
        return content + struct.pack(">iiq", 5, 48, start + 4)

    content = header(len(header(0)))
    for time, frame in enumerate(places):
        content += struct.pack(">f", time) + frame.tobytes()
    path = tmp_path / "run.nc"
    path.write_bytes(content)
    assert np.array_equal(trajectory(path), places)


def test_the_topology_reads_columns_of_fixed_width(tmp_path):
    path = tmp_path / "run.prmtop"
    path.write_text(
        "%VERSION  VERSION_STAMP = V0001.000\n"
        "%FLAG ATOM_NAME\n%FORMAT(20a4)\nN   CA  HB12C   \n"
        "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n       1       3\n"
    )
    tables = topology(path)
    assert tables["ATOM_NAME"] == ["N", "CA", "HB12", "C"]
    assert tables["RESIDUE_POINTER"] == [1, 3]


def test_calm_keeps_a_steady_trace():
    assert np.allclose(calm(np.full(30, 2.5)), 2.5)


def test_crowd_counts_the_others_within_reach():
    places = np.array([[0.0, 0, 0], [5, 0, 0], [12, 0, 0]])
    assert list(crowd(places)) == [1, 2, 1]

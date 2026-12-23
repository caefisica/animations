import numpy as np
import pytest

from animations.helix_data import read

RISE, TWIST, SUGAR, PHOSPHATE = 3.0, 34.0, 7.0, 9.0  # Å, degrees, Å, Å


def crystal(path, tilt):
    """A made-up duplex of ten pairs, laid askew as in a real file."""
    rows = []
    for one, way in (("A", 1), ("B", -1)):
        for step in range(10):
            turn = np.radians(way * TWIST * (step - 4.5) + 75 * way)
            for name, away, lift in (("P", PHOSPHATE, -1.4), ("C1'", SUGAR, 0)):
                across = away * np.cos(turn), away * np.sin(turn)
                rows.append(
                    (name, one, step + 1, (*across, way * RISE * (step - 4.5) + lift))
                )
    text = [
        f"ATOM  {i:5d}  {name:<3s}  DG {one}{step:4d}    "
        + "".join(f"{value:8.3f}" for value in tilt @ np.array(place) + (12, -7, 30))
        + "  1.00 10.00           C"
        for i, (name, one, step, place) in enumerate(rows)
    ]
    path.write_text(
        "\n".join([*text, "HETATM  900  O   HOH A 101       0.0     0.0     0.0"])
    )
    return path


@pytest.fixture
def helix(tmp_path):
    tilt, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    return read(crystal(tmp_path / "made.pdb", tilt * np.linalg.det(tilt)))


def test_the_axis_stands_up_through_the_middle(helix):
    sugars = helix.names == "C1'"
    away = np.hypot(*helix.places[sugars, :2].T)
    assert np.allclose(away, SUGAR, atol=0.01)
    assert abs(helix.places[sugars, 2].mean()) < 0.01


def test_the_strands_climb_in_opposite_ways(helix):
    sugars = helix.names == "C1'"
    for one, way in ((0, 1), (1, -1)):
        climb = np.diff(helix.places[sugars & (helix.strand == one), 2])
        assert np.allclose(climb, way * RISE, atol=0.01)


def test_the_water_of_the_crystal_is_left_out(helix):
    assert len(helix.places) == 40
    assert helix.spine.all()

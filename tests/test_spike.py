import numpy as np
import pytest

from animations.spike_data import Field, atoms, cloud, mended, potential


def slope(points: np.ndarray) -> np.ndarray:
    return points @ (0.5, -1, 2) + 3


def test_the_potential_of_a_grid_file(tmp_path):
    """The last axis runs fastest, and values between points follow a slope."""
    origin, steps, shape = np.array([1.0, 2, 3]), np.array([0.5, 1, 2]), (3, 4, 5)
    places = origin + steps * np.stack(np.indices(shape), -1).reshape(-1, 3)
    numbers = [f"{value:.6e}" for value in slope(places)]
    lines = [" ".join(numbers[k : k + 3]) for k in range(0, len(numbers), 3)]
    path = tmp_path / "map.dx"
    path.write_text(
        "# a map\n"
        "object 1 class gridpositions counts 3 4 5\norigin 1 2 3\n"
        "delta 0.5 0 0\ndelta 0 1 0\ndelta 0 0 2\n"
        "object 3 class array type double rank 0 items 60 data follows\n"
        + "\n".join(lines)
        + '\nattribute "dep" string "positions"\n'
    )
    points = np.array([[1.2, 3.4, 5.1], [1.9, 2.1, 10.5]])
    for block in (7, 1 << 20):
        assert potential(path, block).at(points) == pytest.approx(slope(points))


def test_a_short_grid_file_is_refused(tmp_path):
    path = tmp_path / "map.dx"
    path.write_text(
        "object 1 class gridpositions counts 2 2 2\norigin 0 0 0\n"
        "delta 1 0 0\ndelta 0 1 0\ndelta 0 0 1\n"
        "object 3 class array items 8 data follows\n1 2 3\n4 5\n"
    )
    with pytest.raises(ValueError, match="ends early"):
        potential(path)


def test_atoms_are_read_with_charge_and_radius(tmp_path):
    path = tmp_path / "one.pqr"
    path.write_text(
        "REMARK a test\n"
        "ATOM      1  N   ALA     1      1.000   2.000  -3.000 -0.4700 1.8500\n"
        "HETATM    2  O3  GLT     2      4.000   5.000   6.000 -0.6500 1.7650\nEND\n"
    )
    expected = [[1, 2, -3, -0.47, 1.85], [4, 5, 6, -0.65, 1.765]]
    assert atoms(path) == pytest.approx(np.array(expected))


def test_the_skin_of_one_atom_lies_at_its_radius():
    field = cloud(
        (41, 41, 41), np.zeros(3), 0.5, np.array([[10.0, 10, 10]]), np.ones(1) * 2
    )
    assert field[24, 20, 20] == pytest.approx(1)
    assert field[23, 20, 20] > 1 > field[25, 20, 20]


def test_only_a_faulty_spot_changes():
    points = np.stack(np.meshgrid(*[np.arange(20.0)] * 2, [0.0]), -1).reshape(-1, 3)
    volts = np.full(len(points), -0.5)
    spot = np.linalg.norm(points - (10, 10, 0), axis=1)
    volts[spot < 2] = 200
    volts[spot == 0] = -200
    volts[0] = 7
    clean = mended(volts, points)
    assert clean[spot < 2] == pytest.approx(-0.5)
    assert clean[0] == 7
    assert volts[spot == 0] == -200


def test_field_at_a_grid_point():
    values = np.arange(8.0).reshape(2, 2, 2)
    field = Field(values, np.zeros(3), np.ones(3))
    assert field.at(np.array([[1.0, 0, 1]])) == pytest.approx(5)

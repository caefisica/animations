import numpy as np
import pytest

from animations import bravais_sim as sim


def test_the_reciprocal_of_a_face_centred_cube_is_body_centred():
    vectors = sim.reciprocal(sim.CUBIC_F)
    assert sim.CUBIC_F @ vectors.T == pytest.approx(2 * np.pi * np.eye(3))
    expected = 2 * np.pi * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    assert vectors == pytest.approx(expected)


def test_the_first_zone_is_a_truncated_octahedron():
    vertices, edges = sim.zone()
    assert (len(vertices), len(edges)) == (24, 36)
    # Permutations of (0, 1/2, 1), with every sign.
    assert np.sort(np.abs(vertices), axis=1) == pytest.approx(
        np.tile([0, 0.5, 1], (24, 1))
    )
    lengths = [np.linalg.norm(vertices[i] - vertices[j]) for i, j in edges]
    assert lengths == pytest.approx([np.sqrt(0.5)] * 36)


def test_the_first_zone_fills_one_primitive_cell():
    # The solid of edge s has volume 8 sqrt(2) s^3.
    vertices, edges = sim.zone()
    side = np.linalg.norm(vertices[edges[0][0]] - vertices[edges[0][1]])
    cell = abs(np.linalg.det(sim.reciprocal(sim.CUBIC_F))) / (2 * np.pi) ** 3
    assert 8 * np.sqrt(2) * side**3 == pytest.approx(cell) == pytest.approx(4)


@pytest.mark.parametrize(
    ("crystal", "allowed", "peak"),
    [
        ("NaCl", lambda h, k: h % 2 == k % 2 == 0, 64),
        ("Si", lambda h, k: h % 2 == k % 2 == 0 and (h + k) % 4 == 0, 64),
    ],
)
def test_cubic_crystals_lose_the_forbidden_spots(crystal, allowed, peak):
    for h in range(-4, 5):
        for k in range(-4, 5):
            expected = peak if allowed(h, k) else 0
            assert sim.intensity(crystal, (h, k, 0)) == pytest.approx(expected)


def test_odd_spots_of_salt_measure_the_difference_of_its_ions():
    factors = {"Na": 10, "Cl": 18}
    assert sim.intensity("NaCl", (1, 1, 1), factors) == pytest.approx((4 * 8) ** 2)
    assert sim.intensity("NaCl", (2, 0, 0), factors) == pytest.approx((4 * 28) ** 2)


def test_the_basal_plane_of_magnesium_has_strong_and_weak_spots():
    for h in range(-3, 4):
        for k in range(-3, 4):
            expected = 4 if (h + 2 * k) % 3 == 0 else 1
            assert sim.intensity("Mg", (h, k, 0)) == pytest.approx(expected)

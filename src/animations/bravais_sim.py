"""Bravais lattices, their reciprocal lattice and what three crystals diffract."""

from itertools import combinations, product

import numpy as np

STEPS = np.array(list(product((-1, 0, 1), repeat=3)))

# Lattice points of each centring, in edges from the middle of the cell.
FACES = np.array([sign * axis / 2 for axis in np.eye(3) for sign in (-1, 1)])
CENTRES = {"P": FACES[:0], "I": np.zeros((1, 3)), "F": FACES, "C": FACES[:2]}

# Primitive vectors of the face-centred cube, in cube edges.
CUBIC_F = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
F_POINTS = np.vstack([np.zeros(3), CUBIC_F])

HEXAGONAL = np.array([[1, 0, 0], [-1 / 2, np.sqrt(3) / 2, 0], [0, 0, 5.21 / 3.21]])

# Atoms of a cell, by element, in cell edges.
CRYSTALS = {
    "NaCl": {"Na": F_POINTS, "Cl": F_POINTS + [0.5, 0, 0]},
    "Si": {"Si": np.vstack([F_POINTS, F_POINTS + 0.25])},
    "Mg": {"Mg": np.array([[0, 0, 0], [1 / 3, 2 / 3, 1 / 2]])},
}


def reciprocal(vectors: np.ndarray) -> np.ndarray:
    """The rows b with a_i . b_j = 2 pi when i = j and zero otherwise."""
    return 2 * np.pi * np.linalg.inv(vectors).T


def wigner_seitz(points: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Vertices and edges of the region closer to the origin than to any point."""
    halves = (points**2).sum(axis=1) / 2
    vertices = []
    for planes in map(list, combinations(range(len(points)), 3)):
        if abs(np.linalg.det(points[planes])) < 1e-9:
            continue
        at = np.linalg.solve(points[planes], halves[planes])
        if (points @ at <= halves + 1e-9).all():
            vertices.append(at)
    vertices = np.unique(np.round(vertices, 9), axis=0)
    touches = np.abs(vertices @ points.T - halves) < 1e-6
    edges = [
        (i, j)
        for i, j in combinations(range(len(vertices)), 2)
        if (touches[i] & touches[j]).sum() >= 2
    ]
    return vertices, edges


def zone() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """First Brillouin zone of the face-centred cube, in 2 pi / a."""
    near = STEPS @ reciprocal(CUBIC_F) / (2 * np.pi)
    size = np.linalg.norm(near, axis=1)
    return wigner_seitz(near[(size > 0.1) & (size < 2.1)])


def intensity(crystal: str, index: tuple[int, int, int], factors=None) -> float:
    """|S|^2 of a cell; `factors` gives each element's, one when left out."""
    total = 0
    for element, places in CRYSTALS[crystal].items():
        factor = (factors or {}).get(element, 1)
        total += factor * np.exp(-2j * np.pi * places @ np.array(index)).sum()
    return abs(total) ** 2

"""Cohesive energies: ionic sums, London's attraction and the argon crystal."""

import numpy as np

COULOMB = 14.399645  # e^2 / (4 pi eps0), eV angstrom
HARTREE = 27.211386  # eV

SALT_DISTANCE = 2.82  # Na-Cl, angstrom
SALT_RANGE = 0.321  # of the repulsion, angstrom
MADELUNG = 1.747565

ARGON_DEPTH, ARGON_SIZE = 0.0104, 3.40  # Lennard-Jones, eV and angstrom
ARGON_POLARIZABILITY = 11.08  # atomic units
ARGON_IONIZATION = 15.76  # eV


def sites(reach: int) -> np.ndarray:
    """Every integer point of a cube around the origin."""
    side = np.arange(-reach, reach + 1)
    return np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)


def by_spheres(reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Radii of the shells of rock salt and the partial Madelung sums."""
    points = sites(reach)
    squares = (points**2).sum(axis=1)
    signs = np.where(points.sum(axis=1) % 2, 1, -1)
    charge = np.bincount(squares, signs)[1 : reach**2 + 1]
    count = np.bincount(squares)[1 : reach**2 + 1]
    radii = np.sqrt(np.arange(1, reach**2 + 1))
    return radii[count > 0], np.cumsum(charge / radii)[count > 0]


def by_cubes(reach: int) -> float:
    """Evjen's sum: ions on a face, edge or corner count 1/2, 1/4 or 1/8."""
    points = sites(reach)
    radii = np.linalg.norm(points, axis=1)
    shares = np.where(np.abs(points) == reach, 0.5, 1).prod(axis=1)
    signs = np.where(points.sum(axis=1) % 2, 1, -1)
    away = radii > 0
    return float((signs * shares)[away] @ (1 / radii[away]))


def salt_energy() -> float:
    """Lattice energy of NaCl per pair of ions, in eV."""
    return -MADELUNG * COULOMB / SALT_DISTANCE * (1 - SALT_RANGE / SALT_DISTANCE)


def london(polarizability: float, ionization: float) -> float:
    """C6 of two equal atoms, in atomic units, from an ionization in eV."""
    return 0.75 * ionization / HARTREE * polarizability**2


def lattice_sum(power: int, reach: int = 30) -> float:
    """Sum of (R / r)^power over a face-centred cubic crystal."""
    points = sites(reach)
    points = points[points.sum(axis=1) % 2 == 0]
    radii = np.linalg.norm(points, axis=1) / np.sqrt(2)
    edge = reach / np.sqrt(2)
    near = radii[(radii > 0) & (radii <= edge)]
    # Beyond the edge the crystal is a continuum of sqrt(2) atoms per R^3.
    tail = 4 * np.pi * np.sqrt(2) / ((power - 3) * edge ** (power - 3))
    return float((near ** -float(power)).sum() + tail)


A12, A6 = lattice_sum(12), lattice_sum(6)


def argon(distance: np.ndarray) -> np.ndarray:
    """Energy per atom of fcc argon, in eV."""
    ratio = ARGON_SIZE / distance
    return 2 * ARGON_DEPTH * (A12 * ratio**12 - A6 * ratio**6)


def argon_minimum() -> tuple[float, float]:
    distance = ARGON_SIZE * (2 * A12 / A6) ** (1 / 6)
    return distance, float(argon(distance))

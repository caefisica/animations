"""An electron in a one-dimensional periodic potential, in plane waves.

Lengths are in units of the lattice constant, wave numbers in units of pi/a,
potentials in hartree and band energies in eV.
"""

import numpy as np

HARTREE = 27.211386  # eV
LATTICE = 4.0  # bohr
FORM = {1: -0.05, 2: -0.02}  # hartree, Fourier components: a well on each ion


def potential(x: np.ndarray | float) -> np.ndarray | float:
    return sum(2 * v * np.cos(2 * np.pi * g * x) for g, v in FORM.items())


def free(k: np.ndarray | float) -> np.ndarray | float:
    """Energy of the free electron, eV."""
    return HARTREE * (k * np.pi / LATTICE) ** 2 / 2


def solve(k: np.ndarray, waves: int) -> tuple[np.ndarray, np.ndarray]:
    """The central equation at each k: energies (k, band) and vectors (k, G, band)."""
    orders = np.arange(waves) - waves // 2
    apart = np.abs(orders[:, None] - orders)
    coupling = sum(v * (apart == g) for g, v in FORM.items()) * HARTREE
    kinetic = free(np.asarray(k, float)[:, None] + 2 * orders)
    return np.linalg.eigh(coupling + kinetic[:, :, None] * np.eye(waves))


def bands(k: np.ndarray, waves: int = 15) -> np.ndarray:
    return solve(k, waves)[0]


def extended(k: np.ndarray) -> np.ndarray:
    """Energy with each band drawn in its own zone."""
    band = np.floor(np.abs(k)).astype(int)
    folded = (k + 1) % 2 - 1
    return np.take_along_axis(bands(folded), band[:, None], axis=1)[:, 0]


def gap() -> float:
    """Between the first two bands, at the edge of the zone."""
    first, second = bands(np.array([1.0]))[0, :2]
    return second - first


def edge_density(x: np.ndarray, band: int, waves: int = 15) -> np.ndarray:
    """|psi|^2 at the edge of the zone, with a mean of one over the cell."""
    vector = solve(np.array([1.0]), waves)[1][0, :, band]
    orders = np.arange(waves) - waves // 2
    phase = np.exp(1j * np.pi * np.multiply.outer(x, 1 + 2 * orders))
    return np.abs(phase @ vector) ** 2

"""Two hydrogen atoms: H2+ from two 1s orbitals and H2 in a minimal basis.

Energies are in eV and distances in angstroms unless a name says atomic units.
"""

from functools import cache
from math import erf

import numpy as np

BOHR, HARTREE = 0.529177, 27.21139
ATOM = -HARTREE / 2

# STO-3G hydrogen: exponents and coefficients of normalised Gaussians.
EXPONENTS = np.array([3.42525091, 0.62391373, 0.16885540])
COEFFICIENTS = np.array([0.15432897, 0.53532814, 0.44463454])


def overlap(distance: np.ndarray | float) -> np.ndarray | float:
    r = np.asarray(distance) / BOHR
    return np.exp(-r) * (1 + r + r * r / 3)


def levels(distance: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Total energy of H2+ in the bonding and the antibonding state."""
    r = np.asarray(distance) / BOHR
    coulomb = 1 / r - np.exp(-2 * r) * (1 + 1 / r)
    exchange = np.exp(-r) * (1 + r)
    s = overlap(distance)
    bonding = ATOM + HARTREE * (1 / r - (coulomb + exchange) / (1 + s))
    antibonding = ATOM + HARTREE * (1 / r - (coulomb - exchange) / (1 - s))
    return bonding, antibonding


def densities(z: np.ndarray, distance: float) -> dict[str, np.ndarray]:
    """Densities on the axis, in units of an atom's density at its nucleus."""
    first, second = (
        np.exp(-np.abs(z - side * distance / 2) / BOHR) for side in (-1, 1)
    )
    return {
        "atoms": first**2 + second**2,
        "shared": 2 * first * second,
        "bonding": (first + second) ** 2,
        "antibonding": (first - second) ** 2,
    }


def boys(t: float) -> float:
    return 1 - t / 3 if t < 1e-8 else 0.5 * np.sqrt(np.pi / t) * erf(np.sqrt(t))


@cache
def integrals(r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlap, core and repulsion integrals at a distance in atomic units."""
    centres = 0.0, r
    weights = COEFFICIENTS * (2 * EXPONENTS / np.pi) ** 0.75
    pairs = {}
    s, core = np.zeros((2, 2)), np.zeros((2, 2))
    for i, a_at in enumerate(centres):
        for j, b_at in enumerate(centres):
            pairs[i, j] = []
            for a, wa in zip(EXPONENTS, weights, strict=True):
                for b, wb in zip(EXPONENTS, weights, strict=True):
                    p, mu = a + b, a * b / (a + b)
                    gap = (a_at - b_at) ** 2
                    weight = wa * wb * np.exp(-mu * gap)
                    middle = (a * a_at + b * b_at) / p
                    pairs[i, j].append((p, middle, weight))
                    one = weight * (np.pi / p) ** 1.5
                    s[i, j] += one
                    core[i, j] += one * mu * (3 - 2 * mu * gap)
                    core[i, j] -= sum(
                        weight * 2 * np.pi / p * boys(p * (middle - at) ** 2)
                        for at in centres
                    )
    repulsion = np.zeros((2, 2, 2, 2))
    for (i, j), left in pairs.items():
        for (k, m), right in pairs.items():
            repulsion[i, j, k, m] = sum(
                wp
                * wq
                * 2
                * np.pi**2.5
                / (p * q * np.sqrt(p + q))
                * boys(p * q / (p + q) * (x - y) ** 2)
                for p, x, wp in left
                for q, y, wq in right
            )
    return s, core, repulsion


def hydrogen(distance: float) -> float:
    """Energy of H2 minus two atoms: two configurations in the same basis."""
    r = distance / BOHR
    s, core, repulsion = integrals(r)
    orbitals = np.array([[1, 1], [1, -1]]) / np.sqrt(
        2 * np.array([[1 + s[0, 1]], [1 - s[0, 1]]])
    )
    one = np.einsum("pi,pj,ij->p", orbitals, orbitals, core)
    both = np.einsum(
        "pi,pj,qk,qm,ijkm->pq", orbitals, orbitals, orbitals, orbitals, repulsion
    )
    mixed = np.einsum(
        "i,j,k,m,ijkm->", orbitals[0], orbitals[1], orbitals[0], orbitals[1], repulsion
    )
    states = np.array(
        [
            [2 * one[0] + both[0, 0], mixed],
            [mixed, 2 * one[1] + both[1, 1]],
        ]
    )
    return HARTREE * (np.linalg.eigvalsh(states)[0] + 1 / r - 2 * lone())


@cache
def lone() -> float:
    """Energy of one atom in the same basis, in hartrees."""
    weights = COEFFICIENTS * (2 * EXPONENTS / np.pi) ** 0.75
    p = EXPONENTS[:, None] + EXPONENTS
    mu = EXPONENTS[:, None] * EXPONENTS / p
    kinetic = 3 * mu * (np.pi / p) ** 1.5
    return float(weights @ (kinetic - 2 * np.pi / p) @ weights)

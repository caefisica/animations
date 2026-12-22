"""A molecule of two unequal atoms: the two-level model, and HeH+ in a minimal basis.

Energies are in eV and distances in angstroms unless a name says atomic units.
"""

from functools import cache

import numpy as np

from animations.molecule_sim import BOHR, COEFFICIENTS, EXPONENTS, HARTREE, boys

H_ZETA = 1.24
HE_ZETA = 1.685  # lowest energy of a lone helium atom in this basis
SLATER = EXPONENTS / H_ZETA**2  # Gaussians for a 1s orbital of exponent 1
BOND = 0.774  # measured length of HeH+


def polarity(x: np.ndarray | float) -> np.ndarray | float:
    """How unevenly the bond is shared, for x half the gap over the coupling."""
    return x / np.sqrt(1 + np.square(x))


def covalency(x: np.ndarray | float) -> np.ndarray | float:
    return 1 / np.sqrt(1 + np.square(x))


def share(x: np.ndarray | float) -> np.ndarray | float:
    """The part of a bonding electron on the atom of the lower level."""
    return (1 + polarity(x)) / 2


def integrals(
    r: float, zetas: tuple[float, float], charges: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlap, core and repulsion integrals at a distance in atomic units."""
    centres = 0.0, r
    exponents = [SLATER * zeta**2 for zeta in zetas]
    weights = [COEFFICIENTS * (2 * each / np.pi) ** 0.75 for each in exponents]
    s, core, pairs = np.zeros((2, 2)), np.zeros((2, 2)), {}
    for i, j in np.ndindex(2, 2):
        a, b = np.meshgrid(exponents[i], exponents[j], indexing="ij")
        p, mu = a + b, a * b / (a + b)
        gap = (centres[i] - centres[j]) ** 2
        weight = np.outer(weights[i], weights[j]) * np.exp(-mu * gap)
        middle = (a * centres[i] + b * centres[j]) / p
        one = weight * (np.pi / p) ** 1.5
        s[i, j] = one.sum()
        core[i, j] = (one * mu * (3 - 2 * mu * gap)).sum()
        for charge, at in zip(charges, centres, strict=True):
            pull = np.vectorize(boys)(p * (middle - at) ** 2)
            core[i, j] -= (charge * weight * 2 * np.pi / p * pull).sum()
        pairs[i, j] = p.ravel(), middle.ravel(), weight.ravel()
    repulsion = np.zeros((2, 2, 2, 2))
    for left, (p, x, wp) in pairs.items():
        for right, (q, y, wq) in pairs.items():
            total = p[:, None] + q
            push = np.vectorize(boys)(p[:, None] * q / total * (x[:, None] - y) ** 2)
            scale = 2 * np.pi**2.5 / (p[:, None] * q * np.sqrt(total))
            repulsion[left + right] = wp @ (scale * push) @ wq
    return s, core, repulsion


def field(
    r: float, zetas: tuple[float, float], charges: tuple[float, float], filled: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Self-consistent energy in hartrees, density, Fock and overlap matrices.

    `filled` is the number of orbitals that hold two electrons.
    """
    s, core, repulsion = integrals(r, zetas, charges)
    values, vectors = np.linalg.eigh(s)
    root = vectors @ np.diag(values**-0.5) @ vectors.T
    density, fock = np.zeros((2, 2)), core
    for _ in range(200):
        orbitals = root @ np.linalg.eigh(root @ fock @ root)[1][:, :filled]
        new = 2 * orbitals @ orbitals.T
        settled = np.abs(new - density).max() < 1e-10
        density = new
        fock = core + np.einsum("kl,ijkl->ij", density, repulsion)
        fock -= np.einsum("kl,ikjl->ij", density, repulsion) / 2
        if settled:
            break
    energy = np.sum(density * (core + fock)) / 2 + charges[0] * charges[1] / r
    return float(energy), density, fock, s


@cache
def helium() -> float:
    """Energy of one atom in hartrees."""
    _, core, repulsion = integrals(50, (HE_ZETA, HE_ZETA), (2, 0))
    return float(2 * core[0, 0] + repulsion[0, 0, 0, 0])


@cache
def hydride(distance: float) -> float:
    """Energy of HeH+ minus He and H+, with the best exponent for the helium."""

    def energy(zeta: float) -> float:
        return field(distance / BOHR, (zeta, H_ZETA), (2, 1), 1)[0]

    zetas = np.linspace(1.6, 2.5, 7)
    for _ in range(3):
        energies = [energy(zeta) for zeta in zetas]
        best = int(np.clip(np.argmin(energies), 1, 5))
        zetas = np.linspace(zetas[best - 1], zetas[best + 1], 7)
    return HARTREE * (min(energies) - helium())


@cache
def pair(distance: float) -> float:
    """Energy of two helium atoms minus that of both apart."""
    energy = field(distance / BOHR, (HE_ZETA, HE_ZETA), (2, 2), 2)[0]
    return HARTREE * (energy - 2 * helium())


def populations() -> tuple[float, float]:
    """Electrons on the He and on the H of HeH+, shared overlap halved (Mulliken)."""
    _, density, _, s = field(BOND / BOHR, (2.0925, H_ZETA), (2, 1), 1)
    helium_part, hydrogen_part = np.diag(density @ s)
    return float(helium_part), float(hydrogen_part)


def asymmetry() -> float:
    """x of HeH+, from its Fock matrix between orthogonal orbitals."""
    _, _, fock, s = field(BOND / BOHR, (2.0925, H_ZETA), (2, 1), 1)
    values, vectors = np.linalg.eigh(s)
    root = vectors @ np.diag(values**-0.5) @ vectors.T
    levels = root @ fock @ root
    return float((levels[1, 1] - levels[0, 0]) / 2 / abs(levels[0, 1]))

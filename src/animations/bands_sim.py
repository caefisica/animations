"""Bands of aluminium and silicon from an empirical pseudopotential.

Wave vectors are in units of 2 pi / a. Energies are in eV.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

RYDBERG = 13.605693  # eV
BOHR = 0.529177  # angstrom
CUTOFF = 20  # keeps the 113 plane waves with |G|^2 up to this

POINTS = {
    "L": (0.5, 0.5, 0.5),
    "Γ": (0, 0, 0),
    "X": (1, 0, 0),
    "W": (1, 0.5, 0),
    "K": (0.75, 0.75, 0),
}
PATH = "LΓXWKΓ"


@dataclass(frozen=True)
class Crystal:
    side: float  # of the cubic cell, angstrom
    form: dict[int, float]  # potential in rydbergs at each |G|^2
    basis: int  # atoms per lattice point, 1 for fcc and 2 for diamond


# S. Yang et al., Phys. Rev. B 50 (1994): V(111) and V(200).
ALUMINIUM = Crystal(4.05, {3: 0.0179, 4: 0.0562}, 1)
EMPTY = Crystal(4.05, {}, 1)
# Cohen and Bergstresser, Phys. Rev. 141, 789 (1966), Table II.
SILICON = Crystal(5.43, {3: -0.21, 8: 0.04, 11: 0.08}, 2)


def plane_waves() -> np.ndarray:
    """Reciprocal lattice vectors of the fcc lattice: all odd or all even."""
    side = np.arange(-5, 6)
    grid = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)
    same = (grid % 2 == grid[:, :1] % 2).all(axis=1)
    return grid[same & ((grid**2).sum(axis=1) <= CUTOFF)]


def bands(waves: np.ndarray, crystal: Crystal, count: int) -> np.ndarray:
    """The lowest `count` energies at each wave vector, (vectors, count)."""
    lattice = plane_waves()
    step = lattice[:, None] - lattice[None]
    square = (step**2).sum(axis=-1)
    potential = np.zeros(square.shape)
    for length, value in crystal.form.items():
        potential[square == length] = value
    if crystal.basis == 2:
        potential *= np.cos(np.pi / 4 * step.sum(axis=-1))
    unit = (2 * np.pi * BOHR / crystal.side) ** 2
    kinetic = unit * ((waves[:, None] + lattice[None]) ** 2).sum(axis=-1)
    diagonal = np.eye(len(lattice)) * kinetic[:, None, :]
    return RYDBERG * np.linalg.eigvalsh(potential + diagonal)[:, :count]


def path(per_unit: int = 120) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Wave vectors along PATH, their distance walked, and where each point falls."""
    corners = [np.array(POINTS[name], float) for name in PATH]
    waves, walked, stops = [corners[0][None]], [np.zeros(1)], [0.0]
    for start, stop in pairwise(corners):
        length = np.linalg.norm(stop - start)
        share = np.linspace(0, 1, round(per_unit * length) + 1)[1:]
        waves.append(start + share[:, None] * (stop - start))
        walked.append(stops[-1] + share * length)
        stops.append(stops[-1] + length)
    return np.concatenate(waves), np.concatenate(walked), stops


def fermi_energy(crystal: Crystal, electrons: int, mesh: int = 30) -> float:
    """Above the bottom of the lowest band, with two electrons per state."""
    share = (np.arange(mesh) + 0.5) / mesh
    cell = np.stack(np.meshgrid(share, share, share, indexing="ij"), -1).reshape(-1, 3)
    # Swapping two axes of the cubic crystal does not change the energies.
    cell, times = np.unique(np.sort(cell, axis=1), axis=0, return_counts=True)
    waves = cell @ np.array([(-1, 1, 1), (1, -1, 1), (1, 1, -1)], float)
    parts = np.array_split(waves, mesh)
    energy = np.concatenate([bands(part, crystal, 8) for part in parts])
    order = np.argsort(energy, axis=None)
    held = np.cumsum(2 * np.repeat(times, 8)[order])
    top = energy.flat[order[np.searchsorted(held, electrons * mesh**3)]]
    return top - bands(np.zeros((1, 3)), crystal, 1).item()


def gap(crystal: Crystal, filled: int) -> tuple[float, float]:
    """The gap above `filled` bands from Γ to X, and where its far side is."""
    along = np.linspace(0, 1, 401)
    energy = bands(along[:, None] * np.array([1.0, 0, 0]), crystal, filled + 1)
    lowest = int(energy[:, filled].argmin())
    return energy[lowest, filled] - energy[:, filled - 1].max(), along[lowest]

"""Density of states, carriers and effective masses from the bands.

Energies are in eV and densities in states per eV and primitive cell, both spins.
"""

from functools import lru_cache

import numpy as np

from animations.bands_sim import (
    BOHR,
    RYDBERG,
    SILICON,
    Crystal,
    bands,
    gap,
    mesh_bands,
)

BOLTZMANN = 8.617333e-5  # eV/K
MOLAR = 96485.33e3  # mJ/mol in one eV per particle
WIDTH = 0.15  # of the gaussian that smooths the histogram
FINE = 30  # points along each side of the mesh behind the printed numbers
VALENCE = 4  # filled bands of silicon


@lru_cache
def states(crystal: Crystal, mesh: int) -> tuple[np.ndarray, np.ndarray]:
    """Energies and weights, from the bottom band or from silicon's valence top."""
    energy, times = mesh_bands(crystal, mesh, 10)
    zero = VALENCE - 1 if crystal == SILICON else 0
    energy = energy - bands(np.zeros((1, 3)), crystal, VALENCE)[0, zero]
    return energy, 2 * times / times.sum()


def density(energies: np.ndarray, crystal: Crystal, mesh: int) -> np.ndarray:
    found, weights = states(crystal, mesh)
    away = (np.asarray(energies)[:, None, None] - found) / WIDTH
    heights = np.exp(-(away**2) / 2) / (WIDTH * np.sqrt(2 * np.pi))
    return (weights[:, None] * heights).sum(axis=(1, 2))


def free_fermi(electrons: int, crystal: Crystal) -> float:
    """Of as many free electrons per atom, with four atoms in the cubic cell."""
    wave = (3 * np.pi**2 * 4 * electrons / crystal.side**3) ** (1 / 3)
    return RYDBERG * (BOHR * wave) ** 2


def free_density(energies: np.ndarray, electrons: int, crystal: Crystal) -> np.ndarray:
    fermi = free_fermi(electrons, crystal)
    return 1.5 * electrons / fermi * np.sqrt(np.maximum(energies, 0) / fermi)


def heat_constant(density_at_fermi: float) -> float:
    """The linear term of the electronic heat, in mJ/(mol K^2)."""
    return np.pi**2 / 3 * BOLTZMANN**2 * density_at_fermi * MOLAR


def carriers(kelvin: float) -> float:
    """Conduction electrons per cell of pure silicon, as many as its holes."""
    energy, weights = states(SILICON, FINE)
    thermal = BOLTZMANN * kelvin
    electrons = weights @ np.exp(-energy[:, VALENCE:] / thermal).sum(axis=1)
    holes = weights @ np.exp(energy[:, :VALENCE] / thermal).sum(axis=1)
    return np.sqrt(electrons * holes)


def masses(step: float = 0.01) -> tuple[float, float]:
    """Along and across the axis at silicon's conduction minimum, in electron masses."""
    centre = np.array([gap(SILICON, VALENCE)[1], 0, 0])
    unit = RYDBERG * (2 * np.pi * BOHR / SILICON.side) ** 2
    found = []
    for way in np.eye(3)[:2]:
        waves = centre + step * np.array([-1, 0, 1])[:, None] * way
        before, here, after = bands(waves, SILICON, VALENCE + 1)[:, VALENCE]
        found.append(2 * unit * step**2 / (before - 2 * here + after))
    return found[0], found[1]

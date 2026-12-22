"""The ideal Fermi gas at any temperature, by integration.

Energies are in E_F, temperatures in T_F and heat capacities in N k_B.
"""

from functools import cache

import numpy as np

COLD = 0.005  # below this the chemical potential is E_F to one part in 10^4


def occupation(energy: np.ndarray | float, t: float) -> np.ndarray:
    """The Fermi-Dirac factor f(E)."""
    energy = np.asarray(energy, float)
    if t < 1e-4:
        return (energy <= 1).astype(float)
    x = (energy - chemical_potential(t)) / t
    return 1 / (np.exp(np.clip(x, -700, 700)) + 1)


def filling(mu: float, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Energies, f at each, and the states each stands for, per particle."""
    # With E = s^2 the density of states has no kink at zero.
    s = np.linspace(0, np.sqrt(max(mu, 0) + 40 * t), 6001)
    energy = s**2
    f = 1 / (np.exp(np.clip((energy - mu) / t, -700, 700)) + 1)
    return energy, f, 3 * s**2 * (s[1] - s[0])


@cache
def chemical_potential(t: float) -> float:
    """The mu that keeps the number of particles."""
    if t < COLD:
        return 1.0
    low, high = -20 * t, 1.0
    for _ in range(50):
        mu = (low + high) / 2
        _, f, states = filling(mu, t)
        low, high = (mu, high) if (f * states).sum() < 1 else (low, mu)
    return (low + high) / 2


def heat_capacity(t: float) -> float:
    """C_v = dU/dT at constant N, as the spread in energy of the thermal layer."""
    energy, f, states = filling(chemical_potential(t), t)
    layer = f * (1 - f) * states
    mean = (layer * energy).sum() / layer.sum()
    return (layer * (energy - mean) ** 2).sum() / t**2

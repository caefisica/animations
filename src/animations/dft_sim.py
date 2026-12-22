"""Atoms in the local density approximation: Kohn-Sham on a radial grid.

Hartree atomic units. Exchange is Dirac's; correlation is that of Perdew and
Zunger, Phys. Rev. B 23, 5048 (1981), without spin polarisation.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.polynomial import legendre

POINTS, FARTHEST = 160, 40.0
MIDDLE = 1.0  # about half of the grid lies closer to the nucleus than this
MIXING = 0.23  # share of the new density in each turn
TOLERANCE = 1e-7  # hartree, between turns
MOST_TURNS = 200

# Electrons in each (n, l) of the closed shells, and one for hydrogen.
SHELLS = {
    "H": (1, {(1, 0): 1}),
    "He": (2, {(1, 0): 2}),
    "Be": (4, {(1, 0): 2, (2, 0): 2}),
    "Ne": (10, {(1, 0): 2, (2, 0): 2, (2, 1): 6}),
    "Ar": (18, {(1, 0): 2, (2, 0): 2, (2, 1): 6, (3, 0): 2, (3, 1): 6}),
}


@dataclass(frozen=True)
class Atom:
    r: np.ndarray
    charge: np.ndarray  # 4πr²n, electrons per bohr
    waves: dict[tuple[int, int], np.ndarray]  # u = r R, normalised
    levels: dict[tuple[int, int], float]
    energies: np.ndarray  # total energy after each turn

    @property
    def energy(self) -> float:
        return float(self.energies[-1])


def correlation(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Energy per electron and potential."""
    rs = (3 / (4 * np.pi * np.maximum(n, 1e-30))) ** (1 / 3)
    root, log = np.sqrt(rs), np.log(rs)
    bottom = 1 + 1.0529 * root + 0.3334 * rs
    sparse = -0.1423 / bottom
    dense = 0.0311 * log - 0.048 + 0.0020 * rs * log - 0.0116 * rs
    sparse_v = sparse * (1 + 7 / 6 * 1.0529 * root + 4 / 3 * 0.3334 * rs) / bottom
    dense_v = (
        0.0311 * log
        - (0.048 + 0.0311 / 3)
        + 2 / 3 * 0.0020 * rs * log
        - (2 * 0.0116 + 0.0020) / 3 * rs
    )
    return np.where(rs < 1, dense, sparse), np.where(rs < 1, dense_v, sparse_v)


def exchange(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    potential = -((3 * n / np.pi) ** (1 / 3))
    return 0.75 * potential, potential


@dataclass(frozen=True)
class Grid:
    """Legendre nodes x in (-1, 1), stretched to radii from 0 to FARTHEST."""

    x: np.ndarray
    r: np.ndarray
    slope: np.ndarray  # dr/dx
    weight: np.ndarray  # of each radius in an integral
    kinetic: np.ndarray  # -½ d²/dr² on u √weight, with u = 0 at both ends


@cache
def grid(points: int = POINTS) -> Grid:
    order = points + 1
    top = legendre.Legendre.basis(order)
    x = np.sort(top.deriv().roots().real)
    gap = 2 * MIDDLE / FARTHEST
    r = MIDDLE * (1 + x) / (1 - x + gap)
    slope = MIDDLE * (2 + gap) / (1 - x + gap) ** 2
    apart = x[:, None] - x
    np.fill_diagonal(apart, 1)
    kinetic = 1 / apart**2
    np.fill_diagonal(kinetic, order * (order + 1) / (6 * (1 - x**2)))
    weight = 2 / (order * (order + 1) * top(x) ** 2) * slope
    # The sign of the highest polynomial alternates from node to node.
    signs = np.sign(top(x))
    kinetic *= signs[:, None] * signs / (slope[:, None] * slope)
    return Grid(x, r, slope, weight, kinetic)


def repulsion(on: Grid, charge: np.ndarray) -> np.ndarray:
    """Potential of a radial charge, from (r v)'' = -charge / r."""
    root = np.sqrt(on.weight)
    bent = np.linalg.solve(on.kinetic, charge / on.r * root / 2) / root
    return bent / on.r + on.weight @ charge / FARTHEST


def orbitals(on: Grid, felt: np.ndarray, shells) -> dict:
    """Level and u of each occupied orbital."""
    found = {}
    for l in {l for _, l in shells}:
        matrix = on.kinetic + np.diag(felt + l * (l + 1) / (2 * on.r**2))
        levels, waves = np.linalg.eigh(matrix)
        for n, _ in (shell for shell in shells if shell[1] == l):
            u = waves[:, n - l - 1] / np.sqrt(on.weight)
            first = u[np.argmax(np.abs(u) > 1e-2 * np.abs(u).max())]
            found[n, l] = float(levels[n - l - 1]), u * np.sign(first)
    return found


def between(u: np.ndarray, r: np.ndarray) -> np.ndarray:
    """An orbital at any radii, through the polynomial that meets the nodes."""
    on = grid(len(u))
    gap = 2 * MIDDLE / FARTHEST
    x = (r * (1 + gap) - MIDDLE) / (r + MIDDLE)
    slope = MIDDLE * (2 + gap) / (1 - x + gap) ** 2
    order = len(u) + 1
    nodes = np.concatenate([[-1], on.x, [1]])
    heights = np.concatenate([[0], u / np.sqrt(on.slope), [0]])
    end = [2 / (order * (order + 1))]
    share = np.sqrt(np.concatenate([end, on.weight / on.slope, end]))
    share *= (-1.0) ** np.arange(len(nodes))
    away = x[..., None] - nodes
    share = share / np.where(np.abs(away) < 1e-14, 1e-14, away)
    return share @ heights / share.sum(-1) * np.sqrt(slope)


@cache
def solve(name: str, points: int = POINTS) -> Atom:
    protons, shells = SHELLS[name]
    on = grid(points)
    charge, energies = np.zeros(points), []
    while len(energies) < MOST_TURNS:
        hartree = repulsion(on, charge)
        (ex, vx), (ec, vc) = (
            rule(charge / (4 * np.pi * on.r**2)) for rule in (exchange, correlation)
        )
        found = orbitals(on, -protons / on.r + hartree + vx + vc, shells)
        new = sum(count * found[shell][1] ** 2 for shell, count in shells.items())
        # The levels count the repulsion twice; energy of the density put in.
        total = sum(count * found[shell][0] for shell, count in shells.items())
        total += on.weight @ ((ex + ec - vx - vc - hartree / 2) * charge)
        energies.append(total)
        if len(energies) > 2 and abs(energies[-1] - energies[-2]) < TOLERANCE:
            return Atom(
                on.r,
                new,
                {shell: wave for shell, (_, wave) in found.items()},
                {shell: level for shell, (level, _) in found.items()},
                np.array(energies),
            )
        charge = charge + MIXING * (new - charge)
    raise RuntimeError(f"{name}: no convergence in {MOST_TURNS} turns")

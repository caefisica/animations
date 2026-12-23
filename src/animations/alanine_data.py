"""What the energy surface of alanine dipeptide says: its wells, passes and rates."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

DATA = Path("media/alanine")
STEP = 5  # degrees between points of the scan
NAMES = ("C7eq", "C5", "C7ax")
GUESSES = ((-80, 55), (-150, 160), (60, -40))
GAS, BOLTZMANN, PLANCK = 8.314462618e-3, 1.380649e-23, 6.62607015e-34
KELVIN = 300


class Well(NamedTuple):
    name: str
    at: np.ndarray  # φ and ψ in degrees
    energy: float  # kJ/mol


class Route(NamedTuple):
    at: np.ndarray
    along: np.ndarray  # degrees from its start
    energy: np.ndarray


@lru_cache(maxsize=1)
def scan() -> tuple[np.ndarray, np.ndarray, list[str]]:
    data = np.load(DATA / "scan.npz")
    return data["energy"], data["sites"], [str(name) for name in data["names"]]


@lru_cache(maxsize=1)
def spline() -> np.ndarray:
    return coefficients(scan()[0])


def coefficients(level: np.ndarray) -> np.ndarray:
    """Of the periodic cubic spline through the points of a map."""
    wave = 2 * np.pi * np.fft.fftfreq(len(level))
    damp = (4 + 2 * np.cos(wave)) / 6
    return np.fft.ifft2(np.fft.fft2(level) / damp[:, None] / damp).real


def energy(at: np.ndarray, table: np.ndarray | None = None) -> np.ndarray:
    """kJ/mol above the lowest point of the scan, at φ and ψ in degrees.

    `table` holds the coefficients of another map to read instead.
    """
    place = (np.asarray(at, float) + 180) / STEP
    cell = np.floor(place).astype(int)
    t = place - cell
    weights = np.stack(
        [
            (1 - t) ** 3,
            3 * t**3 - 6 * t**2 + 4,
            -3 * t**3 + 3 * t**2 + 3 * t + 1,
            t**3,
        ]
    )
    weights /= 6
    table = spline() if table is None else table
    count = len(table)
    total = 0
    for i in range(4):
        for j in range(4):
            row, column = cell[..., 0] + i - 1, cell[..., 1] + j - 1
            value = table[row % count, column % count]
            total = total + weights[i][..., 0] * weights[j][..., 1] * value
    return total


def slope(at: np.ndarray, reach: float = 0.05) -> np.ndarray:
    steps = np.eye(2) * reach
    return np.stack([energy(at + s) - energy(at - s) for s in steps], -1) / (2 * reach)


@lru_cache(maxsize=1)
def wells() -> tuple[Well, ...]:
    found = []
    for name, guess in zip(NAMES, GUESSES, strict=True):
        at = np.array(guess, float)
        for _ in range(1000):
            at = at - np.clip(4 * slope(at), -1, 1)
        found.append(Well(name, at, float(energy(at))))
    lowest = found[0].energy
    return tuple(well._replace(energy=well.energy - lowest) for well in found)


@lru_cache(maxsize=1)
def path(count: int = 121) -> Route:
    """The easiest way from C7eq to C5, as a string that slides downhill."""
    start, stop = wells()[0].at, wells()[1].at
    line = start + np.linspace(0, 1, count)[:, None] * (stop - start)
    for _ in range(3000):
        line[1:-1] -= np.clip(0.4 * slope(line[1:-1]), -0.5, 0.5)
        along = measured(line)
        even = np.linspace(0, along[-1], count)
        line = np.stack([np.interp(even, along, line[:, k]) for k in range(2)], -1)
    return Route(line, measured(line), energy(line) - energy(start))


def measured(line: np.ndarray) -> np.ndarray:
    return np.r_[0, np.hypot(*np.diff(line, axis=0).T).cumsum()]


@lru_cache(maxsize=1)
def pass_to_c7ax() -> float:
    """The least height that joins C7eq with C7ax, in kJ/mol."""
    turns = np.arange(-180, 180, 1.0)
    level = energy(np.stack(np.meshgrid(turns, turns, indexing="ij"), -1))
    start, stop = (
        tuple(np.rint(wells()[k].at + 180).astype(int) % 360) for k in (0, 2)
    )
    low, high = 0.0, float(level.max())
    while high - low > 0.02:
        middle = (low + high) / 2
        joined = flooded(level < middle, start)[stop]
        low, high = (low, middle) if joined else (middle, high)
    return high - float(energy(wells()[0].at))


def flooded(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """The free cells that a flood from `start` reaches, over the periodic edges."""
    wet = np.zeros_like(free)
    wet[start] = True
    while True:
        wider = wet.copy()
        for axis in (0, 1):
            wider |= np.roll(wet, 1, axis) | np.roll(wet, -1, axis)
        wider &= free
        if (wider == wet).all():
            return wet
        wet = wider


def wait(barrier: float) -> float:
    """Mean time between crossings, in ns."""
    rate = BOLTZMANN * KELVIN / PLANCK * np.exp(-barrier / (GAS * KELVIN))
    return 1e9 / rate


@lru_cache(maxsize=1)
def motion() -> tuple[np.ndarray, float]:
    """φ and ψ at 300 K, and the ps between two of them."""
    data = np.load(DATA / "motion.npz")
    return data["turns"].astype(float), float(data["every"])


@lru_cache(maxsize=1)
def shares() -> np.ndarray:
    """Percent of the run that each well holds: the well below, straight downhill."""
    turns = np.arange(-180, 180, 1.0)
    level = energy(np.stack(np.meshgrid(turns, turns, indexing="ij"), -1))
    count = len(turns)
    # Each cell points at its steepest way down; following the pointers twice as
    # far each time soon ends in a well.
    cells = np.arange(count**2).reshape(count, count)
    drop, down = np.zeros_like(level), cells.copy()
    for step in np.argwhere(np.ones((3, 3))) - 1:
        if not step.any():
            continue
        fall = (level - np.roll(level, step, (0, 1))) / np.hypot(*step)
        down = np.where(fall > drop, np.roll(cells, step, (0, 1)), down)
        drop = np.maximum(drop, fall)
    down = down.ravel()
    for _ in range(12):
        down = down[down]
    at = np.stack(np.unravel_index(down, level.shape), -1) - 180
    homes = np.array([well.at for well in wells()])
    away = (at[:, None] - homes + 180) % 360 - 180
    home = np.hypot(*np.moveaxis(away, -1, 0)).argmin(1).reshape(level.shape)
    visited = np.rint(motion()[0] + 180).astype(int) % count
    return 100 * np.bincount(home[*visited.T], minlength=3) / len(visited)

"""Spin dynamics of a 4 nm maghemite particle whose field is swept: its hysteresis.

`python -m animations.hysteresis_sim` writes `media/hysteresis/hysteresis.npz`.
Every spin follows the Landau-Lifshitz-Gilbert equation at 0 K, stepped with
Heun's method. The field goes from 3 T to -3 T in steps held for 3, 10, 30 or
100 ps; the way back is the same with every sign changed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numba
import numpy as np

from animations.maghemite_sim import BOLTZMANN, bonds, particle

GYRATION = 1.76e11  # 1/(s T)
DAMPING = 1.0
RATE = GYRATION / (1 + DAMPING**2)
SPIN = 5 * 9.2740100783e-24  # J/T
# Some ninety times the bulk value, so that the particle turns within the holds.
UNIAXIAL = 1e-23  # J per cation
TILT = np.radians(8)  # between the field and the easy axis
STEP = 1e-15  # s
FIELDS = np.round(3 - 0.05 * np.arange(121), 2)  # T
HOLDS = (3, 10, 30, 100)  # ps
SWITCH = 2.0  # T, against the moment
WATCHED = 100  # ps


def wiring() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sites' start in the list of neighbours, that list, and the exchange in T."""
    sites, tetrahedral = particle()
    rows: list = [None] * len(sites)
    for chosen, table, strength in bonds(sites, tetrahedral):
        for site, ends, pulls in zip(chosen, table, strength, strict=True):
            real = ends < len(sites)
            rows[site] = ends[real], pulls[real] * BOLTZMANN / SPIN
    first = np.cumsum([0, *(len(ends) for ends, _ in rows)])
    ends = np.concatenate([row[0] for row in rows])
    return first, ends, np.concatenate([row[1] for row in rows]).astype(float)


@numba.njit(fastmath=True, cache=True)
def slope(spins, first, ends, pulls, field, out):
    for i in range(len(spins)):
        x, y, z = field
        for k in range(first[i], first[i + 1]):
            other = spins[ends[k]]
            x += pulls[k] * other[0]
            y += pulls[k] * other[1]
            z += pulls[k] * other[2]
        a, b, c = spins[i]
        z += 2 * UNIAXIAL / SPIN * c
        u, v, w = b * z - c * y, c * x - a * z, a * y - b * x
        out[i, 0] = -RATE * (u + DAMPING * (b * w - c * v))
        out[i, 1] = -RATE * (v + DAMPING * (c * u - a * w))
        out[i, 2] = -RATE * (w + DAMPING * (a * v - b * u))


@numba.njit(fastmath=True, cache=True)
def advance(spins, first, ends, pulls, field, steps):
    before, after = np.empty_like(spins), np.empty_like(spins)
    guess = np.empty_like(spins)
    for _ in range(steps):
        slope(spins, first, ends, pulls, field, before)
        for i in range(len(spins)):
            size = 0.0
            for j in range(3):
                guess[i, j] = spins[i, j] + STEP * before[i, j]
                size += guess[i, j] ** 2
            for j in range(3):
                guess[i, j] /= np.sqrt(size)
        slope(guess, first, ends, pulls, field, after)
        for i in range(len(spins)):
            size = 0.0
            for j in range(3):
                spins[i, j] += STEP / 2 * (before[i, j] + after[i, j])
                size += spins[i, j] ** 2
            for j in range(3):
                spins[i, j] /= np.sqrt(size)


def start() -> np.ndarray:
    """The moment up: the B sites, which are more, point up."""
    _, tetrahedral = particle()
    spins = np.zeros((len(tetrahedral), 3))
    spins[:, 2] = np.where(tetrahedral, -1, 1)
    return spins


AXIS = np.array([np.sin(TILT), 0, np.cos(TILT)])


def sweep(hold: int) -> tuple[np.ndarray, np.ndarray]:
    """The moment along the field and the spins, at the end of each hold in ps."""
    wires, spins = wiring(), start()
    along, shots = [], []
    for field in FIELDS:
        advance(spins, *wires, field * AXIS, round(hold * 1e-12 / STEP))
        along.append(spins.mean(0) @ AXIS)
        shots.append(spins.astype(np.float32))
    return np.array(along), np.array(shots)


def reversal() -> np.ndarray:
    """The moment along the easy axis every 0.1 ps, from down to up."""
    wires, spins = wiring(), -start()
    moments = [spins[:, 2].mean()]
    for _ in range(10 * WATCHED):
        advance(spins, *wires, SWITCH * AXIS, round(1e-13 / STEP))
        moments.append(spins[:, 2].mean())
    return np.array(moments) / abs(moments[0])


def coercivity(along: np.ndarray) -> float:
    """The field, without its sign, where the moment passes zero."""
    after = int(np.flatnonzero(along < 0)[0])
    share = along[after - 1] / (along[after - 1] - along[after])
    return -float(FIELDS[after - 1] + share * (FIELDS[after] - FIELDS[after - 1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/hysteresis"))
    out = parser.parse_args().out
    advance(start(), *wiring(), AXIS, 1)  # fills the cache the processes share
    with ProcessPoolExecutor() as pool:
        turning = pool.submit(reversal)
        loops = list(pool.map(sweep, HOLDS))
    for hold, (along, _) in zip(HOLDS, loops, strict=True):
        print(f"{hold:4d} ps: {coercivity(along):.3f} T")
    sites, tetrahedral = particle()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "hysteresis.npz",
        sites=sites,
        tetrahedral=tetrahedral,
        along=np.array([along for along, _ in loops]),
        spins=loops[-1][1],
        reversal=turning.result(),
    )


if __name__ == "__main__":
    main()

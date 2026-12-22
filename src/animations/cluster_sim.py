"""One hundred argon atoms in a closed box, heated from a crystal to a gas.

Lengths are in nm, times in ps and temperatures in kelvin.
"""

import argparse
import functools
from pathlib import Path

import numpy as np

ATOMS = 100
SIGMA = 0.3405
WELL = 119.8
MASS = 39.948 * 1.66053907 / 1.380649 * 100
BOX = 8.0
FRAMES = 750
STEPS = 340  # per frame
STEP = 0.005
COUPLING = 1.0
# Without this weak pull the recoil of the evaporating atoms pushes the droplet
# into a wall. An atom at a wall gains 40 K.
TRAP = 5.0  # K/nm^2
SEED = 25
CACHE = Path("media/cluster.npz")

RAMP = (0, 80, 170, 340, 410, 560, 750, 880, 1020)
HEAT = (1, 16, 31, 47, 54, 83, 123, 168, 200)


def clock(frame: float) -> float:
    return frame * STEPS * STEP


def temperature(time: float) -> float:
    return float(np.interp(time, RAMP, HEAT))


def crystal() -> np.ndarray:
    """The hundred sites of a cold crystal closest to a point off its axes."""
    corner = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1)
    sites = (cells.reshape(-1, 1, 3) + corner).reshape(-1, 3) * 1.542 * SIGMA
    away = np.linalg.norm(sites - np.array([0.13, 0.05, 0.02]), axis=1)
    chosen = sites[np.argsort(away, kind="stable")[:ATOMS]]
    return chosen - chosen.mean(0)


FIRST, SECOND = np.triu_indices(ATOMS, 1)


def forces(places: np.ndarray) -> tuple[np.ndarray, float]:
    apart = places[FIRST] - places[SECOND]
    square = np.einsum("ij,ij->i", apart, apart)
    sixth = (SIGMA**2 / square) ** 3
    push = (24 * WELL * (2 * sixth**2 - sixth) / square)[:, None] * apart
    total = np.stack(
        [
            np.bincount(FIRST, push[:, k], ATOMS)
            - np.bincount(SECOND, push[:, k], ATOMS)
            for k in range(3)
        ],
        1,
    )
    energy = 4 * WELL * (sixth**2 - sixth).sum() + 0.5 * TRAP * (places**2).sum()
    return total - TRAP * places, float(energy)


def kinetic(speeds: np.ndarray) -> float:
    return 0.5 * MASS * float((speeds**2).sum())


def advance(places, speeds, pull) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One velocity Verlet step between walls that reflect."""
    speeds = speeds + 0.5 * STEP * pull / MASS
    places = places + STEP * speeds
    outside = np.abs(places) > BOX / 2
    places = np.where(outside, np.sign(places) * BOX - places, places)
    speeds = np.where(outside, -speeds, speeds)
    pull, energy = forces(places)
    return places, speeds + 0.5 * STEP * pull / MASS, pull, energy


def rescale(speeds: np.ndarray, target: float, rng: np.random.Generator) -> np.ndarray:
    """The stochastic rescaling of Bussi, Donadio and Parrinello (2007)."""
    freedom = 3 * ATOMS - 3
    keep = np.exp(-STEP / COUPLING)
    ratio = target / (2 * kinetic(speeds))
    first = rng.normal()
    others = rng.chisquare(freedom - 1)
    scale = (
        keep
        + ratio * (1 - keep) * (first**2 + others)
        + 2 * first * np.sqrt(keep * (1 - keep) * ratio)
    )
    return speeds * np.sqrt(scale)


def run(frames: int = FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """Positions (frame, atom, axis) and the measured temperature of each frame."""
    rng = np.random.default_rng(SEED)
    places = crystal()
    speeds = rng.normal(0, np.sqrt(HEAT[0] / MASS), places.shape)
    speeds -= speeds.mean(0)
    pull, _ = forces(places)
    path, heat = [], []
    for frame in range(frames):
        path.append(places.copy())
        warmth = 0.0
        for step in range(STEPS):
            places, speeds, pull, _ = advance(places, speeds, pull)
            speeds = rescale(speeds, temperature(clock(frame + step / STEPS)), rng)
            warmth += 2 * kinetic(speeds) / (3 * ATOMS - 3)
        heat.append(warmth / STEPS)
    return np.array(path, np.float32), np.array(heat)


def droplet(places: np.ndarray) -> int:
    """Atoms in the largest group whose neighbours are closer than 1.5 sigma."""
    apart = np.linalg.norm(places[:, None] - places[None], axis=-1) < 1.5 * SIGMA
    label = np.arange(ATOMS)
    while True:
        lowest = np.where(apart, label[None], ATOMS).min(1)
        if (lowest == label).all():
            return int(np.bincount(label).max())
        label = lowest


@functools.lru_cache(1)
def trajectory() -> tuple[np.ndarray, np.ndarray]:
    stored = np.load(CACHE)
    return stored["path"], stored["heat"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    out = parser.parse_args().cache
    path, heat = run()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, path=path, heat=heat)
    for frame in range(0, FRAMES, 50):
        print(
            f"{clock(frame):6.0f} ps  {temperature(clock(frame)):4.0f} K  "
            f"{heat[frame]:4.0f} K  droplet {droplet(path[frame])}"
        )

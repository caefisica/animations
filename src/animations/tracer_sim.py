"""One large ball adrift in a thin layer of liquid argon.

Lennard-Jones atoms between two soft walls, periodic across the page. Lengths are
in sigma of argon and times in tau, as in `argon_sim`.
"""

import argparse
from pathlib import Path

import numpy as np

from animations.argon_sim import DT, STEPS_PER_FRAME, TEMPERATURE

FRAMES = 800
SIDES = np.array([21.0, 34.0])  # across and up the page
DEPTH = 6.4  # between the walls
DENSITY = 0.8
BALL = 1.9  # diameter of the ball
MASS = BALL**3  # as dense as an argon atom
CUTOFF, SKIN = 2.5, 0.45
STIFF = 60.0  # of the walls
HOT = 2.5  # melts the starting lattice
MELT, COOL, SETTLE = 60, 60, 80  # frames
SEED = 9


def start() -> np.ndarray:
    """The ball first, at the centre, then a lattice with a hole around it."""
    step = (4 / DENSITY) ** (1 / 3)
    sizes = np.array([*SIDES, DEPTH])
    cells = np.maximum(np.rint(sizes / step), 1).astype(int)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) + 0.25
    grid = np.stack(np.meshgrid(*map(np.arange, cells), indexing="ij"), -1)
    atoms = (grid.reshape(-1, 1, 3) + base).reshape(-1, 3) * sizes / cells - sizes / 2
    atoms = atoms[np.linalg.norm(atoms, axis=1) > (1 + BALL) / 2]
    return np.vstack([np.zeros(3), atoms])


def apart(pos: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    d = pos[i] - pos[j]
    d[:, :2] -= SIDES * np.round(d[:, :2] / SIDES)
    return d


def neighbours(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs within reach, found band by band up the page."""
    reach = CUTOFF * (1 + BALL) / 2 + SKIN  # the ball's reach, the longest
    count = int(SIDES[1] / reach)
    band = np.floor((pos[:, 1] / SIDES[1] % 1) * count).astype(int) % count
    members = [np.flatnonzero(band == index) for index in range(count)]
    first, second = [], []
    for index, own in enumerate(members):
        for other in (own, members[(index + 1) % count]):
            i, j = (m.ravel() for m in np.meshgrid(own, other, indexing="ij"))
            if other is own:
                i, j = i[i < j], j[i < j]
            limit = np.where((i == 0) | (j == 0), reach, CUTOFF + SKIN)
            near = (apart(pos, i, j) ** 2).sum(1) < limit**2
            first.append(i[near])
            second.append(j[near])
    return np.concatenate(first), np.concatenate(second)


def forces(
    pos: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, float]:
    i, j = pairs
    size = np.where((i == 0) | (j == 0), (1 + BALL) / 2, 1.0)
    d = apart(pos, i, j) / size[:, None]
    square = (d**2).sum(1)
    live = square < CUTOFF**2
    i, j, d, square, size = i[live], j[live], d[live], square[live], size[live]
    inverse = 1 / square**3
    shift = 1 / CUTOFF**12 - 1 / CUTOFF**6
    energy = float((4 * (inverse**2 - inverse - shift)).sum())
    push = (24 * (2 * inverse**2 - inverse) / square / size)[:, None] * d
    out = np.zeros_like(pos)
    for axis in range(3):
        out[:, axis] = np.bincount(i, push[:, axis], len(pos))
        out[:, axis] -= np.bincount(j, push[:, axis], len(pos))
    past = pos[:, 2] - np.clip(pos[:, 2], -DEPTH / 2, DEPTH / 2)
    out[:, 2] -= STIFF * past
    return out, energy + 0.5 * STIFF * float((past**2).sum())


def masses(count: int) -> np.ndarray:
    mass = np.ones((count, 1))
    mass[0] = MASS
    return mass


def warmth(vel: np.ndarray, mass: np.ndarray) -> float:
    return float((mass * vel**2).sum()) / (3 * len(vel))


def advance(pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """One frame of velocity Verlet, and the total energy after it."""
    mass = masses(len(pos))
    pairs = neighbours(pos)
    force, _ = forces(pos, pairs)
    for _ in range(STEPS_PER_FRAME):
        vel = vel + 0.5 * DT * force / mass
        pos = pos + DT * vel
        force, energy = forces(pos, pairs)
        vel = vel + 0.5 * DT * force / mass
    return pos, vel, energy + 0.5 * float((mass * vel**2).sum())


def settled(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """A liquid at 94.4 K, melted from the lattice and cooled."""
    pos = start()
    mass = masses(len(pos))
    vel = np.random.default_rng(seed).normal(size=pos.shape) * np.sqrt(HOT / mass)
    for frame in range(MELT + COOL + SETTLE):
        pos, vel, _ = advance(pos, vel)
        cooled = np.clip((frame - MELT) / COOL, 0, 1)
        vel *= np.sqrt((HOT + cooled * (TEMPERATURE - HOT)) / warmth(vel, mass))
    vel -= (mass * vel).sum(0) / mass.sum() * np.array([1, 1, 0])
    return pos, vel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/tracer.npy"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    pos, vel = settled(args.seed)
    path, energies, heat = [], [], []
    for _ in range(FRAMES):
        path.append(pos.astype(np.float32))
        pos, vel, energy = advance(pos, vel)
        energies.append(energy)
        heat.append(warmth(vel, masses(len(pos))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, np.array(path))
    drift = (energies[-1] - energies[0]) / len(pos)
    way = np.array(path)[:, 0] - path[0][0]
    print(
        f"{len(pos)} bodies, T* {np.mean(heat):.3f}, energy drift {drift:.1e} per atom,"
        f" ball moved {np.round(way[::100], 1).tolist()}"
    )


if __name__ == "__main__":
    main()

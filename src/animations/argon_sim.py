"""Liquid argon: 864 Lennard-Jones atoms at 94.4 K, integrated in NVE.

Lengths are in sigma, times in tau = sigma sqrt(m / epsilon). One video frame is
FRAME_PS picoseconds of the run, so the clock the reel shows is the real one.
"""

from pathlib import Path

import numpy as np

CELLS = 6
N = 4 * CELLS**3  # 864
DENSITY = 0.818  # 1.374 g/cm^3 in sigma^-3
EPSILON_K = 119.8
TEMPERATURE = 94.4 / EPSILON_K
TAU_PS = 2.156
CUTOFF = 2.5
SKIN = 0.4
FRAME_PS = 3.6 / 30
STEPS_PER_FRAME = 12
DT = FRAME_PS / TAU_PS / STEPS_PER_FRAME
BOX = (N / DENSITY) ** (1 / 3)
SEED = 7


def fcc() -> np.ndarray:
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array(
        [[i, j, k] for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)]
    )
    pos = (cells[:, None, :] + base[None]).reshape(-1, 3)
    return (pos + 0.25) * (BOX / CELLS)


def neighbours(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs closer than cutoff + skin under the minimum image convention."""
    d = pos[:, None, :] - pos[None, :, :]
    d -= BOX * np.round(d / BOX)
    near = (d**2).sum(-1) < (CUTOFF + SKIN) ** 2
    return np.nonzero(np.triu(near, 1))


def forces(pos: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, float]:
    i, j = pairs
    d = pos[i] - pos[j]
    d -= BOX * np.round(d / BOX)
    r2 = (d**2).sum(-1)
    live = r2 < CUTOFF**2
    d, r2 = d[live], r2[live]
    inv6 = 1 / r2**3
    shift = 1 / CUTOFF**12 - 1 / CUTOFF**6
    energy = float((4 * (inv6**2 - inv6) - 4 * shift).sum())
    pair_force = (24 * (2 * inv6**2 - inv6) / r2)[:, None] * d
    out = np.zeros_like(pos)
    for axis in range(3):
        out[:, axis] = np.bincount(i[live], pair_force[:, axis], N) - np.bincount(
            j[live], pair_force[:, axis], N
        )
    return out, energy


def kinetic(vel: np.ndarray) -> float:
    return 0.5 * float((vel**2).sum())


def advance(pos, vel, frames: int, record: bool):
    """Velocity Verlet for `frames` frames. Positions are never wrapped, so the
    recorded path is the unwrapped one."""
    pairs = neighbours(pos)
    force, _ = forces(pos, pairs)
    kept, energies = [], []
    for _ in range(frames):
        if record:
            kept.append(pos.copy())
        pairs = neighbours(pos)
        for _ in range(STEPS_PER_FRAME):
            vel += 0.5 * DT * force
            pos += DT * vel
            force, potential = forces(pos, pairs)
            vel += 0.5 * DT * force
        if record:
            energies.append(potential + kinetic(vel))
    return pos, vel, np.array(kept), np.array(energies)


def trajectory(frames: int, cache: Path | None = None) -> np.ndarray:
    """Unwrapped positions, shape (frames, N, 3), after thermalising."""
    if cache is not None and cache.exists():
        stored = np.load(cache)
        if len(stored) >= frames:
            return stored[:frames]
    rng = np.random.default_rng(SEED)
    pos = fcc()
    vel = rng.normal(0, np.sqrt(TEMPERATURE), (N, 3))
    vel -= vel.mean(0)
    for _ in range(80):  # melt and settle toward the target temperature
        pos, vel, _, _ = advance(pos, vel, 10, False)
        vel *= np.sqrt(TEMPERATURE * 3 * (N - 1) / (2 * kinetic(vel)))
    pos, vel, path, _ = advance(pos, vel, frames, True)
    path = path.astype(np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, path)
    return path


def non_gaussian(path: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """alpha_2 = 3<r^4> / (5<r^2>^2) - 1 of the displacement over each lag (in frames)."""
    out = []
    for lag in lags:
        r2 = ((path[lag:] - path[:-lag]).astype(np.float64) ** 2).sum(-1)
        out.append(3 * (r2**2).mean() / (5 * r2.mean() ** 2) - 1)
    return np.array(out)


def lag_grid(frames: int, count: int = 36) -> np.ndarray:
    return np.unique(np.round(np.logspace(0, np.log10(frames - 1), count)).astype(int))


def displacement_density(path: np.ndarray, frame: int, lag: int, bins: int = 38, top: float = 3.04):
    """Density of |dr| / rms(dr) over `lag` frames ending at `frame`, as bin centres and values."""
    start = max(frame - lag, 0)
    stop = max(frame, start + 1)
    d = np.linalg.norm(path[stop] - path[start], axis=1)
    s = d / np.sqrt((d**2).mean())
    counts, edges = np.histogram(s, bins=bins, range=(0, top))
    return (edges[:-1] + edges[1:]) / 2, counts / (len(s) * (top / bins))


def maxwell(s: np.ndarray) -> np.ndarray:
    """Density of |dr| / rms for a Gaussian (random) step in three dimensions."""
    return np.sqrt(2 / np.pi) * 3**1.5 * s**2 * np.exp(-1.5 * s**2)

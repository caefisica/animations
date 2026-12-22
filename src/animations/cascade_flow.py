"""Decay of a Taylor-Green vortex at Reynolds 1600, solved from the Navier-Stokes equations.

The vortex keeps its mirror symmetries, so every field is a sum of sines and
cosines, and one eighth of the periodic box, from 0 to pi, holds all of it.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

REYNOLDS = 1600
POINTS = 256
SHOTS_PER_UNIT = 30
STEPS_PER_SHOT = 4
END = 10
THREADS = 8

# Along x, y and z: is the field a sum of sines (s) or cosines (c)?
VELOCITY = ("scc", "csc", "ccs")
VORTICITY = ("css", "scs", "ssc")

pool = ThreadPoolExecutor(THREADS)


def by_slabs(work, field: np.ndarray, axis: int) -> np.ndarray:
    """Apply `work` along an axis, in threads over slabs of another axis."""
    out = np.empty_like(field)
    across = 1 if axis == 0 else 0
    edges = np.linspace(0, field.shape[across], 2 * THREADS + 1).astype(int)

    def slab(edge):
        cut = [slice(None)] * 3
        cut[across] = slice(*edge)
        out[tuple(cut)] = np.moveaxis(
            work(np.moveaxis(field[tuple(cut)], axis, -1)), -1, axis
        )

    list(pool.map(slab, pairwise(edges)))
    return out


def sum_cosines(c: np.ndarray) -> np.ndarray:
    last = c.shape[-1] - 1
    c = c * np.float32(last)
    c[..., 0] *= 2
    c[..., -1] *= 2
    return np.fft.irfft(c, n=2 * last)[..., : last + 1]


def sum_sines(c: np.ndarray) -> np.ndarray:
    last = c.shape[-1] - 1
    return np.fft.irfft(np.complex64(-1j * last) * c, n=2 * last)[..., : last + 1]


def find_cosines(f: np.ndarray) -> np.ndarray:
    last = f.shape[-1] - 1
    whole = np.concatenate([f, f[..., -2:0:-1]], axis=-1)
    c = np.fft.rfft(whole).real / np.float32(last)
    c[..., 0] /= 2
    c[..., -1] /= 2
    return c


def find_sines(f: np.ndarray) -> np.ndarray:
    last = f.shape[-1] - 1
    whole = np.concatenate([f, -f[..., -2:0:-1]], axis=-1)
    return -np.fft.rfft(whole).imag / np.float32(last)


def to_space(modes: np.ndarray, kind: str) -> np.ndarray:
    for axis, letter in enumerate(kind):
        modes = by_slabs(sum_sines if letter == "s" else sum_cosines, modes, axis)
    return modes


def to_modes(field: np.ndarray, kind: str) -> np.ndarray:
    for axis, letter in enumerate(kind):
        field = by_slabs(find_sines if letter == "s" else find_cosines, field, axis)
    return field


def mean(field: np.ndarray) -> float:
    """Average over the box, where the outer faces of the eighth count half."""
    weight = np.ones(len(field))
    weight[[0, -1]] = 0.5
    weight /= weight.sum()
    return float(np.einsum("ijk,i,j,k", field.astype(float), weight, weight, weight))


class Flow:
    """Velocity modes, stepped with RK4 and exact viscosity."""

    def __init__(self, points: int, viscosity: float):
        half = points // 2
        self.viscosity = viscosity
        k = np.arange(half + 1, dtype=np.float32)
        self.k = [k[:, None, None], k[None, :, None], k[None, None, :]]
        self.k2 = sum(k * k for k in self.k)
        self.kept = np.ones(self.k2.shape, bool)
        for k in self.k:
            self.kept &= k < points / 3
        self.modes = [np.zeros(self.k2.shape, np.float32) for _ in range(3)]
        self.modes[0][1, 1, 1] = 1
        self.modes[1][1, 1, 1] = -1

    def velocity(self, modes: list[np.ndarray]) -> list[np.ndarray]:
        return [to_space(m, kind) for m, kind in zip(modes, VELOCITY)]

    def vorticity(self, modes: list[np.ndarray]) -> list[np.ndarray]:
        k = self.k
        return [
            to_space(k[b] * modes[a] - k[a] * modes[b], kind)
            for (a, b), kind in zip(((1, 2), (2, 0), (0, 1)), VORTICITY)
        ]

    def push(self, modes: list[np.ndarray]) -> list[np.ndarray]:
        """Velocity cross vorticity, without the part that pressure removes."""
        u, spin = self.velocity(modes), self.vorticity(modes)
        out = [
            to_modes(u[a] * spin[b] - u[b] * spin[a], kind) * self.kept
            for (a, b), kind in zip(((1, 2), (2, 0), (0, 1)), VELOCITY)
        ]
        along = sum(k * f for k, f in zip(self.k, out)) / np.maximum(self.k2, 1)
        return [f - k * along for k, f in zip(self.k, out)]

    def step(self, dt: float) -> None:
        half = np.exp(-self.viscosity * self.k2 * dt / 2).astype(np.float32)
        full = half * half
        start = self.modes
        first = self.push(start)
        second = self.push([half * (u + dt / 2 * f) for u, f in zip(start, first)])
        third = self.push([half * u + dt / 2 * f for u, f in zip(start, second)])
        fourth = self.push([full * u + dt * half * f for u, f in zip(start, third)])
        self.modes = [
            full * u + dt / 6 * (full * a + 2 * half * (b + c) + d)
            for u, a, b, c, d in zip(start, first, second, third, fourth)
        ]

    def spin(self) -> np.ndarray:
        """Size of the vorticity squared."""
        return sum(w * w for w in self.vorticity(self.modes))


def run(out: Path, points: int, end: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    flow = Flow(points, 1 / REYNOLDS)
    dt = 1 / (SHOTS_PER_UNIT * STEPS_PER_SHOT)
    times, losses = [], []
    for shot in range(round(end * SHOTS_PER_UNIT) + 1):
        spin = flow.spin()
        times.append(shot / SHOTS_PER_UNIT)
        losses.append(mean(spin) / REYNOLDS)
        np.save(out / f"spin-{shot:04d}.npy", np.sqrt(spin).astype(np.float16))
        np.savez(out / "loss.npz", time=times, loss=losses)
        print(f"t {times[-1]:.3f}  loss {losses[-1]:.6f}", flush=True)
        for _ in range(STEPS_PER_SHOT):
            flow.step(dt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/cascade"))
    parser.add_argument("--points", type=int, default=POINTS)
    parser.add_argument("--end", type=float, default=END)
    options = parser.parse_args()
    run(options.out, options.points, options.end)

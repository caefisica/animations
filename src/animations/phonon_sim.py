"""Molecular dynamics of a triangular argon crystal and the life of its phonons.

Lengths are in nm, times in ps, energies in kelvin and frequencies in THz.
"""

import argparse
import functools
from pathlib import Path

import numpy as np

SIDE = 48
SIGMA = 0.3401
WELL = 117.7
MASS = 39.948 * 1.66053907 / 1.380649 * 100
STEP = 0.004
SAMPLE = 50  # steps between two velocity samples
SHORT, LONG = (
    800,
    3200,
)  # samples in a segment: 160 ps for the maps, 640 ps for the fits
TEMPERATURES = (1, 2.5, 5, 7.5, 10, 15, 20, 25, 30, 35, 40)
ATOMS_SEEN, SNAPS, SNAP = 18, 240, 20

CELL = np.array([[1, 0], [0.5, 3**0.5 / 2]])
RECIPROCAL = 2 * np.pi * np.linalg.inv(CELL).T
# One of each pair of opposite neighbours, out to twice the spacing.
SHIFTS = np.array(
    [(1, 0), (0, 1), (-1, 1), (1, 1), (-1, 2), (-2, 1), (2, 0), (0, 2), (-2, 2)]
)
BONDS = SHIFTS @ CELL


def slope(r: np.ndarray) -> np.ndarray:
    """V'(r) of the Lennard-Jones potential."""
    return 24 * WELL * (SIGMA**6 / r**7 - 2 * SIGMA**12 / r**13)


def bend(r: np.ndarray) -> np.ndarray:
    """V''(r)."""
    return 24 * WELL * (26 * SIGMA**12 / r**14 - 7 * SIGMA**6 / r**8)


@functools.lru_cache(1)
def rest() -> float:
    """The spacing that leaves the cold crystal without pressure."""
    lengths = np.hypot(*BONDS.T)
    low, high = 1.05 * SIGMA, 1.2 * SIGMA
    for _ in range(60):
        middle = (low + high) / 2
        if (slope(middle * lengths) * lengths).sum() > 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def modes(waves: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic frequencies (..., 2) and polarisations (..., axis, branch).

    `waves` are in units of 1/spacing. Branch 0 is the slower one (TA).
    """
    bonds = spacing * BONDS
    r = np.hypot(*bonds.T)
    along = bonds / r[:, None]
    push = slope(r) / r
    springs = (bend(r) - push)[:, None, None] * along[:, :, None] * along[:, None, :]
    springs = springs + push[:, None, None] * np.eye(2)
    swing = 2 * (1 - np.cos(waves @ BONDS.T))
    squares, vectors = np.linalg.eigh(
        np.einsum("...b,bij->...ij", swing, springs) / MASS
    )
    return np.sqrt(np.clip(squares, 0, None)) / (2 * np.pi), vectors


@functools.lru_cache(1)
def grid() -> np.ndarray:
    """The wave vectors the periodic crystal allows, folded into the first zone."""
    steps = np.arange(SIDE) / SIDE
    waves = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1) @ RECIPROCAL
    turns = np.stack(
        np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1
    ).reshape(-1, 2)
    images = waves[..., None, :] - turns @ RECIPROCAL
    nearest = np.argmin(np.round((images**2).sum(-1), 9), axis=-1)
    return np.take_along_axis(images, nearest[..., None, None], axis=2)[:, :, 0]


@functools.lru_cache(1)
def stars() -> tuple[np.ndarray, np.ndarray]:
    """The star each wave vector of the grid belongs to, and one vector of each.

    The vectors of a star turn or mirror into one another, so their spectra are equal.
    """
    waves = grid().reshape(-1, 2)
    angle = np.arctan2(waves[:, 1], waves[:, 0]) % (np.pi / 3)
    angle = np.minimum(angle, np.pi / 3 - angle)
    size = np.hypot(*waves.T)
    keys = np.round(np.stack([size, size * angle], axis=1), 5) + 0.0
    _, first, star = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    folded = size[first, None] * np.stack(
        [np.cos(angle[first]), np.sin(angle[first])], axis=1
    )
    return star.ravel(), folded


def route() -> np.ndarray:
    """Grid indices from the centre to M, to K and back to the centre."""
    half, third = SIDE // 2, SIDE // 3
    out = [(n, 0) for n in range(half)]
    edge = [(half + n, 2 * n) for n in range(third // 2)]
    back = [(2 * n, n) for n in range(third, -1, -1)]
    return np.array(out + edge + back) % SIDE


class Crystal:
    """Atoms tied to the neighbours they start with, on a periodic lattice."""

    def __init__(self, temperature: float, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        self.temperature = temperature
        self.spacing = rest()
        cells = np.stack(np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij"))
        self.ahead = np.array([self.index(cells, shift) for shift in SHIFTS])
        behind = np.array([self.index(cells, -shift) for shift in SHIFTS])
        self.behind = behind + SIDE**2 * np.arange(len(SHIFTS))[:, None]
        self.offsets = np.zeros((2, SIDE**2))
        self.speeds = self.random.normal(
            0, (2 * temperature / MASS) ** 0.5, (2, SIDE**2)
        )
        self.speeds -= self.speeds.mean(axis=1, keepdims=True)
        self.pull()

    @staticmethod
    def index(cells: np.ndarray, shift: np.ndarray) -> np.ndarray:
        return (
            (cells[0] + shift[0]) % SIDE * SIDE + (cells[1] + shift[1]) % SIDE
        ).ravel()

    def pull(self) -> None:
        """Update the accelerations, the potential energy and the virial."""
        x = (
            self.offsets[0].take(self.ahead)
            - self.offsets[0]
            + self.spacing * BONDS[:, :1]
        )
        y = (
            self.offsets[1].take(self.ahead)
            - self.offsets[1]
            + self.spacing * BONDS[:, 1:]
        )
        inverse = 1 / (x * x + y * y)
        sixth = SIGMA * SIGMA * inverse
        sixth = sixth * sixth * sixth
        push = 24 * WELL * sixth * (1 - 2 * sixth)
        self.potential = 4 * WELL * float((sixth * (sixth - 1)).sum())
        self.virial = float(push.sum())
        push *= inverse
        x *= push
        y *= push
        pulls = [
            part.sum(axis=0) - part.take(self.behind).sum(axis=0) for part in (x, y)
        ]
        self.pulls = np.stack(pulls) / MASS

    def advance(self) -> None:
        self.speeds += STEP / 2 * self.pulls
        self.offsets += STEP * self.speeds
        self.pull()
        self.speeds += STEP / 2 * self.pulls

    def heat(self) -> float:
        """The temperature the atoms' speeds amount to."""
        return MASS * float((self.speeds**2).sum()) / (2 * SIDE**2 - 2)

    def settle(self, time: float) -> None:
        """Reach the temperature and the spacing with no pressure, then fix both."""
        keep = np.exp(-STEP)
        kick = (self.temperature / MASS * (1 - keep**2)) ** 0.5
        seen = []
        steps = round(time / STEP)
        for step in range(steps):
            self.advance()
            if step < steps * 3 // 4:
                self.speeds = keep * self.speeds + kick * self.random.normal(
                    size=(2, SIDE**2)
                )
                self.speeds -= self.speeds.mean(axis=1, keepdims=True)
            if step < steps // 2:
                self.spacing *= 1 + 2e-6 * (self.heat() - self.virial / (2 * SIDE**2))
                seen.append(self.spacing)
            elif step == steps // 2:
                self.spacing = float(np.mean(seen[len(seen) // 2 :]))


class Spectrum:
    """The mean power of every mode over segments of a run."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.kept = round(1.65 * length * SAMPLE * STEP)
        self.sum = np.zeros((SIDE, SIDE, 2, self.kept))
        self.count = 0

    def add(self, amplitudes: np.ndarray) -> None:
        """Add a segment of mode amplitudes, shaped (samples, side, side, branch)."""
        lines = np.fft.fft(amplitudes, axis=0)
        power = (
            np.abs(lines[: self.kept]) ** 2 + np.abs(lines[-np.arange(self.kept)]) ** 2
        )
        self.sum += np.moveaxis(power, 0, -1)
        self.count += 1

    def mean(self, temperature: float) -> np.ndarray:
        """Spectral density over kT in ps, by star and branch; each integrates to one."""
        star, folded = stars()
        flat = self.sum.reshape(SIDE**2, -1)
        total = np.zeros((len(folded), flat.shape[1]))
        np.add.at(total, star, flat)
        total /= np.bincount(star)[:, None]
        scale = (
            MASS * SAMPLE * STEP / (SIDE**2 * self.length * self.count * temperature)
        )
        return (scale * total).reshape(len(folded), 2, self.kept)


def run(
    temperature: float, time: float, settling: float = 200
) -> dict[str, np.ndarray]:
    """Simulate one temperature and return its spectra and a few atoms' paths."""
    crystal = Crystal(temperature, seed=round(10 * temperature))
    crystal.settle(settling)
    _, vectors = modes(grid(), crystal.spacing)
    snaps = []
    for _ in range(SNAPS):
        for _ in range(SNAP):
            crystal.advance()
        snaps.append(
            crystal.offsets.reshape(2, SIDE, SIDE)[:, :ATOMS_SEEN, :ATOMS_SEEN].copy()
        )
    short, long = Spectrum(SHORT), Spectrum(LONG)
    heats = []
    for _ in range(max(1, round(time / (LONG * SAMPLE * STEP)))):
        speeds = np.empty((LONG, 2, SIDE, SIDE), np.float32)
        for sample in range(LONG):
            for _ in range(SAMPLE):
                crystal.advance()
            speeds[sample] = crystal.speeds.reshape(2, SIDE, SIDE)
            heats.append(crystal.heat())
        waves = np.fft.fft2(speeds).astype(np.complex64)
        amplitudes = np.einsum("tapq,pqas->tpqs", waves, vectors.astype(np.float32))
        long.add(amplitudes)
        for start in range(0, LONG, SHORT):
            short.add(amplitudes[start : start + SHORT])
    measured = float(np.mean(heats))
    stretch = crystal.offsets[:, crystal.ahead[:3]] - crystal.offsets[:, None]
    return {
        "temperature": np.array(measured),
        "spacing": np.array(crystal.spacing),
        "short": short.mean(measured).astype(np.float32),
        "long": long.mean(measured).astype(np.float32),
        "atoms": np.array(snaps, np.float32),
        "heats": np.array(heats, np.float32),
        "strain": np.array(np.abs(stretch).max() / crystal.spacing),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--time", type=float, default=7680, help="ps")
    parser.add_argument("--out", type=Path, default=Path("media/phonons"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"{args.temperature:g}K.npz", **run(args.temperature, args.time)
    )


if __name__ == "__main__":
    main()

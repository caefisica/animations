"""Frequencies and lifetimes of the phonons, read from the simulated spectra."""

from dataclasses import dataclass, fields
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from animations import phonon_sim as sim

WINDOW = sim.LONG * sim.SAMPLE * sim.STEP  # ps in a segment
RESOLVED = WINDOW / (2 * np.pi)  # ps, the life whose line is one channel wide
HIGHEST = 1.65  # THz


def line(shift: np.ndarray, rate: float) -> np.ndarray:
    """What a segment of finite length makes of a Lorentzian of half width `rate`.

    `shift` and `rate` are angular, in rad/ps. The peak integrates to one over THz.
    """
    decay = rate - 1j * shift
    return 2 * np.real(1 / decay - (1 - np.exp(-decay * WINDOW)) / (decay**2 * WINDOW))


def model(frequencies: np.ndarray, values: np.ndarray) -> np.ndarray:
    centre, rate, height, floor = values[0], *np.exp(values[1:])
    return height * line(2 * np.pi * (frequencies - centre), rate) + floor


def fit(density: np.ndarray, guess: float) -> tuple[float, float]:
    """Frequency in THz and lifetime in ps of the peak nearest to a harmonic guess.

    The scatter of a power spectrum grows with its mean, so each channel weighs as
    the inverse square of the model.
    """
    frequencies = np.arange(len(density)) / WINDOW
    near = np.flatnonzero(np.abs(frequencies - guess) < max(0.12 * guess, 0.02))
    wide = np.convolve(density, np.ones(5) / 5, "same")
    centre = frequencies[near[wide[near].argmax()]]
    rate = 1 / wide[near].max()
    values = np.array([centre, np.log(rate), 0.0, np.log(0.02 * density[near].mean())])
    for _ in range(4):
        reach = np.clip(np.exp(values[1]) * 6 / (2 * np.pi), 12 / WINDOW, 0.25)
        inside = (np.abs(frequencies - values[0]) < reach) & (frequencies > 0)
        values = climb(frequencies[inside], density[inside], values)
    return values[0], 1 / (2 * np.exp(values[1]))


def climb(
    frequencies: np.ndarray, density: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Maximise the likelihood of a power spectrum by damped scoring steps."""

    def loss(trial: np.ndarray) -> float:
        expected = model(frequencies, trial)
        return float((np.log(expected) + density / expected).sum())

    damping, best = 1e-2, loss(values)
    nudges = np.diag([1e-6, 1e-4, 1e-4, 1e-4])
    for _ in range(60):
        expected = model(frequencies, values)
        slopes = np.array([
            (model(frequencies, values + nudge) - expected) / nudge.sum() / expected
            for nudge in nudges
        ])  # fmt: skip
        square = slopes @ slopes.T
        pull = slopes @ (density / expected - 1)
        step = np.linalg.solve(
            square + damping * np.diag(square.diagonal() + 1e-12), pull
        )
        trial = values + np.clip(step, -1, 1)
        trial[1:] = np.clip(trial[1:], -14, 6)
        if (score := loss(trial)) < best:
            settled = best - score < 1e-7
            values, best, damping = trial, score, damping / 5
            if settled:
                break
        else:
            damping *= 6
            if damping > 1e8:
                break
    return values


@dataclass(frozen=True)
class Lines:
    """The fitted modes of one temperature, by star and branch."""

    temperature: float
    spacing: float
    waves: np.ndarray  # |k| in 1/nm
    harmonic: np.ndarray
    frequencies: np.ndarray
    lives: np.ndarray


def measure(run: dict[str, np.ndarray]) -> Lines:
    """Fit every mode of a run; the uniform slide of the crystal is left out."""
    folded = sim.stars()[1][1:]
    spacing = float(run["spacing"])
    harmonic = sim.modes(folded, sim.rest())[0]
    density = run["long"][1:].astype(float)
    fitted = np.array([
        [fit(density[star, branch], harmonic[star, branch]) for branch in range(2)]
        for star in range(len(folded))
    ])  # fmt: skip
    return Lines(
        float(run["temperature"]),
        spacing,
        np.hypot(*folded.T) / spacing,
        harmonic,
        fitted[..., 0],
        fitted[..., 1],
    )


def load(folder: Path) -> list[dict[str, np.ndarray]]:
    """Every simulated temperature, coldest first."""
    return [dict(np.load(folder / f"{kelvin:g}K.npz")) for kelvin in sim.TEMPERATURES]


def save(folder: Path) -> None:
    """Fit every temperature once and keep the numbers in one file."""
    with Pool() as pool:
        lines = pool.map(measure, load(folder))
    names = [field.name for field in fields(Lines)]
    np.savez_compressed(
        folder / "lines.npz",
        **{name: np.array([getattr(each, name) for each in lines]) for name in names},
    )


def fitted(folder: Path) -> list[Lines]:
    """The saved fits, coldest first."""
    with np.load(folder / "lines.npz") as saved:
        columns = {name: saved[name] for name in saved}
    return [
        Lines(**{name: column[index] for name, column in columns.items()})
        for index in range(len(sim.TEMPERATURES))
    ]


def power(x: np.ndarray, y: np.ndarray) -> float:
    """The exponent n of y = c x^-n, by least squares of the logarithms."""
    return -float(np.polyfit(np.log(x), np.log(y), 1)[0])


if __name__ == "__main__":
    save(Path("media/phonons"))

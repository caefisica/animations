"""What five networks learned about the energy of alanine dipeptide, and what not."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import alanine_data

DATA = Path("media/learner")
C7EQ, C5, C7AX = range(3)
ONE = 0  # the network the film follows
POINTS = 72  # of the map, along each angle


@lru_cache(maxsize=1)
def answers() -> dict[str, np.ndarray]:
    with np.load(DATA / "answers.npz") as kept:
        return dict(kept)


def truth() -> np.ndarray:
    return alanine_data.scan()[0]


def turns() -> np.ndarray:
    """φ and ψ of every shape the molecule took, in degrees."""
    return answers()["turns"]


def seen() -> np.ndarray:
    """The cells of the map the molecule was ever in."""
    return answers()["seen"]


def exam(after: bool = False) -> np.ndarray:
    """The energies the network gives over the whole map."""
    return answers()["again" if after else "exams"][ONE]


def misses(after: bool = False) -> tuple[float, float]:
    """Mean error where the molecule went and where it never did."""
    off = np.abs(exam(after) - truth())
    return float(off[seen()].mean()), float(off[~seen()].mean())


def grade() -> float:
    """Mean error on the shapes held back from the training."""
    return float(answers()["misses"][ONE, -1])


def spread() -> np.ndarray:
    """How far apart the five answers are, cell by cell."""
    return np.ptp(answers()["exams"], axis=0)


def cell(at: np.ndarray) -> tuple[int, int]:
    row, column = np.rint((np.asarray(at) + 180) / alanine_data.STEP).astype(int)
    return row % POINTS, column % POINTS


def lost_well() -> tuple[int, int]:
    """The cell of C7ax, a well that the molecule never reached."""
    return cell(alanine_data.wells()[C7AX].at)


@lru_cache(maxsize=1)
def wall() -> tuple[int, int]:
    """The cell at the top of the easiest way from C7eq to C7ax."""
    level = truth()
    start, stop = cell(alanine_data.wells()[C7EQ].at), lost_well()
    for height in np.sort(level, axis=None):
        if alanine_data.flooded(level <= height, start)[stop]:
            row, column = np.argwhere(level == height)[0]
            return int(row), int(column)
    raise ValueError("the wells never join")


def slowing() -> float:
    """How many times longer a crossing takes with the wall the network gives."""
    extra = exam()[wall()] - truth()[wall()]
    return float(np.exp(extra / (alanine_data.GAS * alanine_data.KELVIN)))


def samples(costs: tuple[float, ...] = (0.5, 6, 12, 21)) -> np.ndarray:
    """Held-back shapes with about these costs: which one, its cost, the answer."""
    held = answers()
    picks = [int(np.abs(held["held_truth"] - cost).argmin()) for cost in costs]
    return np.stack(
        [
            held["held"][picks],
            held["held_truth"][picks],
            held["held_answers"][ONE][picks],
        ],
        -1,
    )


def pit() -> np.ndarray:
    """The cells at the bottom of C7ax."""
    level, at = truth(), lost_well()
    return alanine_data.flooded(level < level[at] + 2.5, at)


def section() -> tuple[np.ndarray, np.ndarray]:
    """A point of the cut through C7ax and C7eq, and its direction outwards."""
    start, stop = (alanine_data.wells()[k].at for k in (C7AX, C7EQ))
    along = (stop - start) / np.hypot(*(stop - start))
    return start, np.array([along[1], -along[0]])


def grounds(count: int) -> tuple[np.ndarray, np.ndarray]:
    """The true heights and the network's, in kJ/mol, on a square of points."""
    side = np.linspace(-180, 180, count)
    at = np.stack(np.meshgrid(side, side, indexing="ij"), -1)
    network = alanine_data.coefficients(exam().astype(float))
    return alanine_data.energy(at), alanine_data.energy(at, network)

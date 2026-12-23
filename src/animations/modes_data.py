"""The main motions of phospholipase A2, from 15 published runs laid together.

uv run python -m animations.modes_data FOLDER

FOLDER is the cPLA2 archive of the Amaro Lab (https://amarolab.ucsd.edu/data.php),
unpacked: five conditions, three runs of 500 ns each.
Braza, Dennis and Amaro, J. Phys. Chem. Lett. 2025.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np

from animations.c2_data import BACKBONE, atoms
from animations.exon_data import Trajectory

SHOTS = Path("media/modes")
STORE = SHOTS / "modes.npz"
LOOP = 495, 540  # residues that carry the first mode
DRAWN = 12  # the run drawn: calcium and PIP2, first of three
KEYS = 31  # snapshots the picture passes through
ROUNDS = 4  # of laying every frame over the mean


@dataclass(frozen=True)
class Modes:
    residues: np.ndarray
    rmsf: np.ndarray  # Å, of each residue
    weight: np.ndarray  # share of each residue in the first mode
    sizes: np.ndarray  # variance along each mode, Å², largest first
    along: np.ndarray  # q1 of each frame, Å: run, frame
    names: np.ndarray  # of the atoms drawn
    owners: np.ndarray  # their residues
    keys: np.ndarray  # places, Å: snapshot, atom, axis
    passed: np.ndarray  # q1 of those snapshots


def laid(places: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Every frame turned and moved onto the target."""
    held = places - places.mean(1, keepdims=True)
    left, _, right = np.linalg.svd(
        np.einsum("fni,nj->fij", held, target - target.mean(0))
    )
    left[:, :, -1] *= np.sign(np.linalg.det(left @ right))[:, None]
    return held @ (left @ right)


def modes(runs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Variance along each mode, the modes in columns, and q1 of each frame."""
    middle = runs[0][0]
    for _ in range(ROUNDS):
        held = [laid(run, middle) for run in runs]
        middle = np.mean([run.mean(0) for run in held], 0)
    moved = [(run - middle).reshape(len(run), -1) for run in held]
    spread = sum(move.T @ move for move in moved) / sum(map(len, moved))
    sizes, vectors = np.linalg.eigh(spread)
    sizes, vectors = sizes[::-1], vectors[:, ::-1]
    return sizes, vectors, np.array([move @ vectors[:, 0] for move in moved])


def needed(sizes: np.ndarray, share: float) -> int:
    """How many modes hold a share of the variance."""
    return int(np.searchsorted(np.cumsum(sizes) / sizes.sum(), share)) + 1


def excess(values: np.ndarray) -> float:
    """Kurtosis over that of a Gaussian."""
    away = values - values.mean()
    return float((away**4).mean() / (away**2).mean() ** 2 - 3)


def path(places: np.ndarray, along: np.ndarray, count: int) -> np.ndarray:
    """Snapshots in the order of q1, chosen so that each is near the next."""
    groups = np.array_split(np.argsort(along), count)
    flat = places.reshape(len(places), -1)
    cost, came = np.zeros(len(groups[0])), []
    for before, after in pairwise(groups):
        apart = ((flat[before][:, None] - flat[after][None]) ** 2).sum(-1)
        total = cost[:, None] + apart
        came.append(total.argmin(0))
        cost = total.min(0)
    chosen = [int(cost.argmin())]
    for back in reversed(came):
        chosen.append(int(back[chosen[-1]]))
    return np.array([group[at] for group, at in zip(groups, chosen[::-1], strict=True)])


def settled(places: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Frames without the drift and the turn in the plane of the membrane."""
    flat = places[..., :2] - places[:, inner, :2].mean(1, keepdims=True)
    points = flat[..., 0] + 1j * flat[..., 1]
    turn = (points[:, inner].conj() * points[0, inner]).sum(1)
    points = points * (turn / abs(turn))[:, None]
    return np.stack([points.real, points.imag, places[..., 2]], -1)


def gather(folder: Path) -> Modes:
    runs = []
    for number, run in enumerate(sorted(folder.glob("0*/rep*"))):
        names, residues = atoms(next(run.glob("*.psf")))
        steps = Trajectory(next(run.glob("*.dcd")))
        carbon = names == "CA"
        backbone = np.isin(names, BACKBONE)
        frames = [steps.frame(index)[backbone] for index in range(len(steps))]
        inner = carbon[backbone]
        runs.append(np.array([frame[inner] for frame in frames], float))
        if number == DRAWN:
            shown = settled(np.array(frames, float), inner)
            held = inner
            kept = names[backbone], residues[backbone]
    sizes, vectors, along = modes(runs)
    first = vectors[:, 0].reshape(-1, 3)
    chosen = path(shown[:, held], along[DRAWN], KEYS)
    every = (sizes * vectors**2).sum(1).reshape(-1, 3).sum(1)
    return Modes(
        residues[carbon],
        np.sqrt(every),
        (first**2).sum(1),
        sizes,
        along,
        *kept,
        shown[chosen].astype(np.float32),
        along[DRAWN][chosen],
    )


@lru_cache(maxsize=1)
def saved() -> Modes:
    if not STORE.exists():
        raise SystemExit("run `mise run modes-data FOLDER` first")
    with np.load(STORE) as store:
        return Modes(**store)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    found = gather(parser.parse_args().folder)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE, **vars(found))
    loop = (found.residues >= LOOP[0]) & (found.residues <= LOOP[1])
    print(f"mode 1: {found.sizes[0] / found.sizes.sum():.3f} of the variance")
    print(f"the loop holds {found.weight[loop].sum():.3f} of it")
    print("modes for 50 % and 90 %:", *(needed(found.sizes, s) for s in (0.5, 0.9)))
    print(f"excess kurtosis of q1: {excess(found.along):.2f}")


if __name__ == "__main__":
    main()

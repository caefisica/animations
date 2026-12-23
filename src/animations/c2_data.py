"""How much the C2 domain of phospholipase A2 moves, from 15 published runs.

uv run python -m animations.c2_data FOLDER

FOLDER is the cPLA2 archive of the Amaro Lab (https://amarolab.ucsd.edu/data.php),
unpacked: five conditions, three runs of 500 ns each.
Braza, Dennis and Amaro, J. Phys. Chem. Lett. 2025.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.exon_data import Trajectory, fit
from animations.lipase_data import C2, calm

SHOTS = Path("media/c2")
STORE = SHOTS / "c2.npz"
SHOWN = 0, 4  # the conditions drawn: water, and calcium with PIP2
BACKBONE = "N", "CA", "C", "O"
CALM = 2  # frames averaged to each side
RESIDUES = np.arange(C2[0], C2[1] + 1)


@dataclass(frozen=True)
class Domain:
    swing: np.ndarray  # RMSF against the whole protein, Å: condition, run, residue
    inner: np.ndarray  # the same against the domain itself
    names: np.ndarray  # of the atoms drawn
    residues: np.ndarray
    places: np.ndarray  # Å: shown condition, frame, atom, axis


def atoms(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Names and residue numbers in a PSF file."""
    lines = path.read_text().splitlines()
    start = next(row for row, line in enumerate(lines) if "!NATOM" in line)
    count = int(lines[start].split()[0])
    rows = [line.split() for line in lines[start + 1 : start + 1 + count]]
    return np.array([row[4] for row in rows]), np.array([int(row[2]) for row in rows])


def flutter(places: np.ndarray, on: np.ndarray) -> np.ndarray:
    """RMSF of each atom, with the atoms `on` laid over their mean."""
    first = np.array([fit(frame, places[0], on) for frame in places])
    middle = first.mean(0)
    held = np.array([fit(frame, middle, on) for frame in first])
    return np.sqrt(((held - held.mean(0)) ** 2).sum(-1).mean(0))


def overall(rmsf: np.ndarray) -> np.ndarray:
    """One number for a run: the root mean square over the residues."""
    return np.sqrt((rmsf**2).mean(-1))


def apart(runs: np.ndarray) -> np.ndarray:
    """How far each condition is from the first, in standard errors."""
    error = runs.var(1, ddof=1) / runs.shape[1]
    return (runs[0].mean() - runs.mean(1)) / np.sqrt(error[0] + error)


def gather(folder: Path) -> Domain:
    swing, inner, places = [], [], []
    target = None
    for condition, runs in enumerate(sorted(folder.glob("0*"))):
        for number, run in enumerate(sorted(runs.glob("rep*"))):
            names, residues = atoms(next(run.glob("*.psf")))
            path = Trajectory(next(run.glob("*.dcd")))
            carbon = names == "CA"
            inside = (residues >= C2[0]) & (residues <= C2[1])
            drawn = inside & np.isin(names, BACKBONE)
            frames = [path.frame(index) for index in range(len(path))]
            carbons = np.array([frame[carbon] for frame in frames])
            within = inside[carbon]
            swing.append(flutter(carbons, np.full(len(within), True))[within])
            inner.append(flutter(carbons, within)[within])
            if condition in SHOWN and number == 0:
                kept = np.array([frame[drawn] for frame in frames])
                on = names[drawn] == "CA"
                target = kept[0] - kept[0][on].mean(0) if target is None else target
                held = np.array([fit(frame, target, on) for frame in kept])
                places.append(calm(held, CALM))
                shown = names[drawn], residues[drawn]
    return Domain(
        np.reshape(swing, (-1, 3, len(RESIDUES))),
        np.reshape(inner, (-1, 3, len(RESIDUES))),
        *shown,
        np.array(places, np.float32),
    )


@lru_cache(maxsize=1)
def domain() -> Domain:
    if not STORE.exists():
        raise SystemExit("run `mise run c2-data FOLDER` first")
    with np.load(STORE) as saved:
        return Domain(**saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    found = gather(parser.parse_args().folder)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE, **vars(found))
    swing, inner = overall(found.swing), overall(found.inner)
    print("against the protein, Å:", swing.mean(1).round(2))
    print("against itself, Å:", inner.mean(1).round(2))
    print("standard errors from water:", apart(swing).round(2))


if __name__ == "__main__":
    main()

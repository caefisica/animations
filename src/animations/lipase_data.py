"""Cytosolic phospholipase A2 on a membrane, from a published run.

uv run python -m animations.lipase_data FOLDER

FOLDER is 05_withCal_withPIP2/rep1 of the cPLA2 archive of the Amaro Lab
(https://amarolab.ucsd.edu/data.php), unpacked: 500 ns in 500 frames.
Braza, Dennis and Amaro, J. Phys. Chem. Lett. 2025.

The run was published without its lipids and ions. The membrane and the two
calcium ions come from the structure it started from, and so they do not move.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.exon_data import Trajectory, fit

SHOTS = Path("media/lipase")
STORE = SHOTS / "lipase.npz"
# Part of the page of each picture: left, top, right, bottom.
BOXES = {
    "whole": (60, 130, 1040, 900),
    "domain": (130, 1070, 470, 1640),
    "site": (580, 1070, 990, 1640),
}
C2 = 17, 138  # residues of the domain that holds the calcium
PIP2 = "SAPI"  # name of that lipid in the file
SLICE = -42, -14  # Å along y of the middles of the lipids shown
REACH = 12  # Å within which atoms crowd each other


@dataclass(frozen=True)
class Lipase:
    names: np.ndarray  # of the heavy atoms of the protein
    kinds: np.ndarray  # name of the residue
    residues: np.ndarray
    shown: np.ndarray  # places, Å: frame, atom, axis
    lipids: np.ndarray  # places of the heavy atoms of a slice of the membrane, Å
    crowded: np.ndarray  # how many atoms of the membrane each has around
    marked: np.ndarray  # those of PIP2
    calcium: np.ndarray  # places of the ions beside the domain of the first frame


@dataclass(frozen=True)
class Atoms:
    names: np.ndarray
    kinds: np.ndarray
    residues: np.ndarray
    segments: np.ndarray
    places: np.ndarray


def structure(path: Path) -> Atoms:
    """The atoms of a PDB file with names of up to four letters for residues."""
    rows = [
        line
        for line in path.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    return Atoms(
        np.array([row[12:16].strip() for row in rows]),
        np.array([row[17:21].strip() for row in rows]),
        np.array([int(row[22:26]) for row in rows]),
        np.array([row[72:76].strip() for row in rows]),
        np.array([[float(row[at : at + 8]) for at in (30, 38, 46)] for row in rows]),
    )


def crowd(places: np.ndarray, reach: float = REACH, block: int = 2000) -> np.ndarray:
    """How many atoms each atom has within reach."""
    size = (places**2).sum(-1)
    counts = []
    for start in range(0, len(places), block):
        part = slice(start, start + block)
        apart = size[part, None] + size - 2 * places[part] @ places.T
        counts.append((apart < reach**2).sum(-1) - 1)
    return np.concatenate(counts)


def calm(places: np.ndarray, width: int) -> np.ndarray:
    """Mean of each frame with up to `width` more at each side."""
    total = np.cumsum(np.concatenate([0 * places[:1], places]), 0, dtype=float)
    frames = np.arange(len(places))
    width = np.minimum(width, np.minimum(frames, frames[::-1]))
    count = (2 * width + 1).reshape(-1, *[1] * (places.ndim - 1))
    return (total[frames + width + 1] - total[frames - width]) / count


def domain(names: np.ndarray, residues: np.ndarray) -> np.ndarray:
    """Which atoms are Cα of the C2 domain."""
    return (names == "CA") & (residues >= C2[0]) & (residues <= C2[1])


def sliced(membrane: Atoms) -> np.ndarray:
    """Which atoms belong to a lipid whose middle lies in the slice."""
    names = np.char.add(membrane.kinds, membrane.residues.astype(str))
    _, lipid = np.unique(names, return_inverse=True)
    middle = np.bincount(lipid, membrane.places[:, 1]) / np.bincount(lipid)
    return ((middle > SLICE[0]) & (middle < SLICE[1]))[lipid]


def gather(folder: Path) -> Lipase:
    start = structure(folder / "MD_files" / "step5_input.pdb")
    run = Trajectory(folder / "C5.nowatnoions.dcd")
    heavy = np.array([not name.startswith("H") for name in start.names])
    protein = np.flatnonzero(heavy & (start.segments == "PROA"))
    membrane = Atoms(
        *(array[heavy & (start.segments == "MEMB")] for array in vars(start).values())
    )
    crowded = crowd(membrane.places)
    kept = sliced(membrane)
    names, residues = start.names[protein], start.residues[protein]
    shown = np.array([run.frame(index)[protein] for index in range(len(run))])
    ions = start.places[start.kinds == "CAL"]
    held = np.concatenate([start.places[protein], ions])
    onto = np.concatenate([shown[0], ions])
    calcium = fit(held, onto, np.flatnonzero(domain(names, residues)))[-len(ions) :]
    return Lipase(
        names,
        start.kinds[protein],
        residues,
        shown.astype(np.float32),
        membrane.places[kept],
        crowded[kept],
        membrane.kinds[kept] == PIP2,
        calcium,
    )


@lru_cache(maxsize=1)
def lipase() -> Lipase:
    if not STORE.exists():
        raise SystemExit("run `mise run lipase-data FOLDER` first")
    with np.load(STORE) as saved:
        return Lipase(**saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run = gather(parser.parse_args().folder)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE, **vars(run))
    print(f"{len(run.shown)} frames of {len(run.names)} atoms, {len(run.lipids)} fixed")


if __name__ == "__main__":
    main()

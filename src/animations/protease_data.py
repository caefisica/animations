"""The main protease of SARS-CoV-2 with its inhibitor N3, from a published run.

uv run python -m animations.protease_data FOLDER

FOLDER is 6LU7_dimer_2N3 of the main protease archive of the Amaro Lab
(https://amarolab.ucsd.edu/data.php), unpacked. Its first run is the one shown:
200 ns in 1000 frames, both protomers with N3 in the site, not bonded.
Sztain, Amaro and McCammon, J. Chem. Inf. Model. 2021, 61, 3495.
"""

import argparse
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.exon_data import fit

SHOTS = Path("media/protease")
STORE = SHOTS / "protease.npz"
# Part of the page of each picture: left, top, right, bottom.
BOXES = {"whole": (60, 130, 1020, 880), "site": (90, 975, 532, 1734)}
PROTOMER = 306  # residues in each half of the dimer
STEP = 0.2  # ns between stored frames
EVERY = 2  # stored frames between shown ones
CALM = 5  # shown frames averaged to each side of a point of the traces
LETTER = {"a": str, "I": int, "E": float}
KINDS = {1: "i1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8"}


@dataclass(frozen=True)
class Run:
    names: np.ndarray  # of the heavy atoms
    kinds: np.ndarray  # name of the residue
    residues: np.ndarray  # number of the residue, from 1 in each protomer
    chains: np.ndarray  # A and B; X and Y for the inhibitor of each
    shown: np.ndarray  # places, Å: frame, atom, axis
    protein: np.ndarray  # RMSD of the Cα of protomer A, Å, for each shown frame
    ligand: np.ndarray  # RMSD of its inhibitor, Å


def topology(path: Path) -> dict[str, list]:
    """The tables of an Amber topology."""
    tables, table, width, kind = {}, [], 0, str
    for line in path.read_text().splitlines():
        if line.startswith("%FLAG"):
            table = tables[line.split()[1]] = []
        elif line.startswith("%FORMAT"):
            shape = line[line.index("(") + 1 : line.index(")")]
            letter = next(mark for mark in shape if mark in LETTER)
            kind = LETTER[letter]
            width = int(shape.split(letter)[1].split(".")[0])
        elif not line.startswith("%"):
            cells = range(0, len(line), width)
            table += [kind(line[at : at + width].strip()) for at in cells]
    return tables


class Reader:
    """Reads the header of a classic NetCDF file."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 4

    def number(self, form: str = ">i") -> int:
        (value,) = struct.unpack_from(form, self.data, self.at)
        self.at += struct.calcsize(form)
        return value

    def name(self) -> str:
        size = self.number()
        text = self.data[self.at : self.at + size].decode()
        self.at += (size + 3) // 4 * 4
        return text

    def skip_notes(self) -> None:
        self.number()
        for _ in range(self.number()):
            self.name()
            kind, count = self.number(), self.number()
            size = 1 if kind == 2 else np.dtype(KINDS[kind]).itemsize
            self.at += (count * size + 3) // 4 * 4


def trajectory(path: Path) -> np.ndarray:
    """Places of every atom in every frame of an Amber NetCDF run, in Å."""
    data = path.read_bytes()
    if data[:3] != b"CDF":
        raise ValueError(f"{path} is not a classic NetCDF file")
    read = Reader(data)
    frames = read.number()
    read.number()
    sizes = [(read.name(), read.number())[1] for _ in range(read.number())]
    read.skip_notes()
    read.number()
    record, start, atoms = 0, 0, 0
    for _ in range(read.number()):
        name = read.name()
        axes = [read.number() for _ in range(read.number())]
        read.skip_notes()
        read.number()
        size, begin = read.number(), read.number(">i" if data[3] == 1 else ">q")
        if axes and sizes[axes[0]] == 0:
            record += size
        if name == "coordinates":
            start, atoms = begin, sizes[axes[1]]
    return np.stack(
        [
            np.frombuffer(data, ">f4", 3 * atoms, start + frame * record)
            for frame in range(frames)
        ]
    ).reshape(frames, atoms, 3)


def wander(places: np.ndarray) -> np.ndarray:
    """RMSD of every frame from the first, Å."""
    return np.sqrt(((places - places[0]) ** 2).sum(-1).mean(-1))


def calm(trace: np.ndarray) -> np.ndarray:
    """Running mean; the ends of the trace stand for what lies beyond them."""
    window = np.full(2 * CALM + 1, 1 / (2 * CALM + 1))
    return np.convolve(np.pad(trace, CALM, mode="edge"), window, "valid")


def crowd(places: np.ndarray, reach: float = 8) -> np.ndarray:
    """How many atoms each atom has within reach."""
    size = (places**2).sum(-1)
    apart = size[:, None] + size - 2 * places @ places.T
    return (apart < reach**2).sum(-1) - 1


def gather(folder: Path) -> Run:
    tables = topology(folder / f"{folder.name}.prmtop")
    names = np.array(tables["ATOM_NAME"])
    starts = np.array(tables["RESIDUE_POINTER"]) - 1
    index = np.repeat(np.arange(len(starts)), np.diff([*starts, len(names)]))
    kinds = np.array(tables["RESIDUE_LABEL"])[index]
    second = index > PROTOMER
    chains = np.where(second, "B", "A")
    chains[kinds == "N3I"] = np.where(second[kinds == "N3I"], "Y", "X")
    residues = index - (PROTOMER + 1) * second + 1
    heavy = np.array([not name.startswith("H") for name in names])
    places = trajectory(folder / "1" / f"{folder.name}.nc")[:, heavy].astype(float)
    names, kinds, residues, chains = (
        array[heavy] for array in (names, kinds, residues, chains)
    )
    core = (names == "CA") & (chains == "A")
    places = np.array([fit(frame, places[0], core) for frame in places])
    return Run(
        names,
        kinds,
        residues,
        chains,
        places[::EVERY].astype(np.float32),
        calm(wander(places[::EVERY, core])),
        calm(wander(places[::EVERY, chains == "X"])),
    )


@lru_cache(maxsize=1)
def protease() -> Run:
    if not STORE.exists():
        raise SystemExit("run `mise run protease-data FOLDER` first")
    with np.load(STORE) as saved:
        return Run(**saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run = gather(parser.parse_args().folder)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE, **vars(run))
    print(f"{len(run.shown)} frames of {len(run.names)} atoms")
    print(f"protomer {run.protein[-1]:.2f} Å, inhibitor {run.ligand[-1]:.2f} Å")


if __name__ == "__main__":
    main()

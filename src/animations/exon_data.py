"""Numbers and shown frames from published simulations of nsp14 with nsp10 and RNA.

The Amaro Lab shares the trajectories at https://amarolab.ucsd.edu/data.php
(Moeller and others, PNAS 2022). `python -m animations.exon_data PSF DCD` reads
the topology and the NAMD trajectory, both unpacked, and keeps what the two
reels need.
"""

import argparse
import struct
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np

DATA = Path("media/exon/exon.npz")
FRAMES = 840  # shown frames, for the longest of the two reels
TUBES, SWING = 190, 456  # frames of the hinge reel where its other scenes start
CALM = 9  # width of the average that takes the shiver out of them, in stored frames
EXON, HINGE, MTASE = (1, 287), (288, 299), (300, 525)  # residues of nsp14
PARTS = "exon", "mtase", "nsp10", "rna", "mg", "zn"
CATALYTIC = 90, 92, 191, 243, 268, 273


@dataclass(frozen=True)
class Topology:
    names: np.ndarray
    parts: np.ndarray  # of PARTS
    residues: np.ndarray  # numbered within each chain

    def carbons(self, part: str, span: tuple[int, int] = (1, 999)) -> np.ndarray:
        """Indices of the Cα atoms of some residues of a part."""
        inside = (self.residues >= span[0]) & (self.residues <= span[1])
        return np.flatnonzero((self.names == "CA") & (self.parts == part) & inside)


def topology(path: Path) -> Topology:
    """The file numbers all residues in a row: Mg, nsp14, 3 Zn, nsp10, 2 Zn, RNA, Mg."""
    text = path.read_text().split("!NATOM")
    count = int(text[0].split()[-1])
    rows = [line.split() for line in text[1].splitlines()[1 : count + 1]]
    serial = np.array([int(row[1]) for row in rows])
    names = np.array([row[3] for row in rows])
    starts = np.array([1, 2, 289, 527, 530, 660, 662, 678])
    kinds = np.array(["mg", "exon", "mtase", "zn", "nsp10", "zn", "rna", "mg"])
    first = np.array([0, 1, 1, 526, 529, 659, 661, 677])  # number before residue 1
    run = np.searchsorted(starts, serial, side="right") - 1
    return Topology(names, kinds[run], serial - first[run])


class Trajectory:
    """Frames of a DCD file, read as they are asked for."""

    def __init__(self, path: Path) -> None:
        start = 0
        with path.open("rb") as file:
            for _ in range(3):
                file.seek(start)
                (length,) = struct.unpack("<i", file.read(4))
                record = file.read(length)
                if start == 0:
                    cell = struct.unpack("<i", record[44:48])[0]
                start += length + 8
        (self.atoms,) = struct.unpack("<i", record)
        self.skip = 56 if cell else 0
        size = self.skip + 3 * (4 * self.atoms + 8)
        frames = (path.stat().st_size - start) // size
        self.rows = np.memmap(path, np.uint8, "r", start, (frames, size))

    def __len__(self) -> int:
        return len(self.rows)

    def frame(self, index: int) -> np.ndarray:
        """Places of the atoms in Å, (atoms, 3)."""
        columns = self.rows[index, self.skip :].tobytes()
        whole = np.frombuffer(columns, "<f4").reshape(3, self.atoms + 2)
        return whole[:, 1:-1].T.astype(float)


def fit(places: np.ndarray, target: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Turn and move places so that the atoms `on` lie best over the target."""
    middle, goal = places[on].mean(0), target[on].mean(0)
    left, _, right = np.linalg.svd((places[on] - middle).T @ (target[on] - goal))
    left[:, 2] *= np.sign(np.linalg.det(left @ right))
    return (places - middle) @ left @ right + goal


def bend(exon: np.ndarray, hinge: np.ndarray, mtase: np.ndarray) -> np.ndarray:
    """Angle at the hinge between the centres of the two domains, in degrees."""
    u, v = exon - hinge, mtase - hinge
    sizes = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos((u * v).sum(-1) / sizes))


def wander(places: np.ndarray) -> np.ndarray:
    """RMSF of each atom over (frames, atoms, 3)."""
    return np.sqrt(((places - places.mean(0)) ** 2).sum(-1).mean(0))


def replicas(places: np.ndarray) -> np.ndarray:
    """Where the three runs start in the joined file, and its length.

    The methyltransferase drifts within a run and jumps where one follows another.
    """
    jumps = np.linalg.norm(np.diff(places.mean(1), axis=0), axis=1)
    return np.sort(np.r_[0, np.argsort(jumps)[-2:] + 1, len(places)])


@dataclass(frozen=True)
class Exon:
    names: np.ndarray
    parts: np.ndarray
    residues: np.ndarray
    shown: np.ndarray  # Å, (FRAMES, atoms, 3), the exonuclease held still
    angle: np.ndarray  # degrees, of every stored frame
    gap: np.ndarray  # Å, from Mg to the last phosphorus of the RNA
    starts: np.ndarray  # of each replica, and the end
    rmsf: np.ndarray  # Å, (replicas, Cα atoms)
    wide: np.ndarray  # index in `names` of those Cα atoms


@lru_cache(maxsize=1)
def exon() -> Exon:
    with np.load(DATA) as file:
        return Exon(**file)


def played(frame: float) -> float:
    """The shown frame that a frame of the hinge reel draws.

    The opening plays part of the run, the tubes hold one place and the last scene
    plays all of it.
    """
    speed = (FRAMES - 1) / (FRAMES - 1 - SWING)
    shown = speed * (min(frame, TUBES) if frame < SWING else frame - SWING)
    return min(shown, FRAMES - 1)


def centres(top: Topology, places: np.ndarray) -> list[np.ndarray]:
    """Of the exonuclease, the hinge and the methyltransferase, over any frames."""
    spans = ("exon", EXON), ("mtase", HINGE), ("mtase", MTASE)
    return [places[..., top.carbons(*span), :].mean(-2) for span in spans]


def gather(top: Topology, run: Trajectory) -> dict[str, np.ndarray]:
    still = top.carbons("exon")
    wide = np.concatenate([top.carbons(part) for part in ("exon", "mtase", "nsp10")])
    ion = np.flatnonzero(top.parts == "mg")[1]
    last = np.flatnonzero((top.names == "P") & (top.residues == 8))[0]
    target = run.frame(0)
    chain = np.empty((len(run), len(wide), 3), np.float32)
    middle, gap = np.empty((len(run), 3, 3)), np.empty(len(run))
    for index in range(len(run)):
        places = fit(run.frame(index), target, still)
        chain[index] = places[wide]
        middle[index] = centres(top, places)
        gap[index] = np.linalg.norm(places[ion] - places[last])
    angle = bend(*middle.swapaxes(0, 1))
    starts = replicas(chain[:, top.parts[wide] == "mtase"])
    spans = list(pairwise(starts))
    rmsf = np.array([wander(chain[a:b]) for a, b in spans])
    a, b = max(spans, key=lambda span: np.ptp(calm(angle[slice(*span)])))
    heavy = np.array([not name.startswith("H") for name in top.names])
    shown = np.empty((FRAMES, heavy.sum(), 3), np.float32)
    reach = 3 * CALM
    for count, at in enumerate(np.linspace(a + reach, b - 1 - reach, FRAMES)):
        near = np.arange(int(at) - reach, min(int(at) + reach + 1, b))
        weight = np.exp(-(((near - at) / CALM) ** 2) / 2)
        places = [fit(run.frame(one), target, still)[heavy] for one in near]
        shown[count] = np.tensordot(weight / weight.sum(), places, 1)
    kept = np.cumsum(heavy) - 1
    return {
        "names": top.names[heavy],
        "parts": top.parts[heavy],
        "residues": top.residues[heavy],
        "shown": shown,
        "angle": angle,
        "gap": gap,
        "starts": starts,
        "rmsf": rmsf,
        "wide": kept[wide],
    }


def calm(values: np.ndarray) -> np.ndarray:
    weight = np.exp(-((np.arange(-3 * CALM, 3 * CALM + 1) / CALM) ** 2) / 2)
    return np.convolve(values, weight / weight.sum(), "valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("psf", type=Path)
    parser.add_argument("dcd", type=Path)
    args = parser.parse_args()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DATA, **gather(topology(args.psf), Trajectory(args.dcd)))


if __name__ == "__main__":
    main()

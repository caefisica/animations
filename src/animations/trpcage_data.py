"""What both runs of the Trp-cage measure: shape, bonds and folds."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from animations.trpcage_sim import END, FRAME, JUMP

DATA = Path("media/trpcage/trpcage.npz")
SHOTS = Path("media/trpcage/shots")
FRAMES = 900
BOX = 0, 262, 1080, 802  # part of the page with the pictures: left, top, right, bottom
KINDS = "hélice α", "hélice 3₁₀", "hebra β", "PPII", "giro", "ovillo"
LETTERS = ("HI", "G", "EB", "P", "TS")  # of DSSP, a string for each kind but the last
COLORS = "#A82613", "#DA7A25", "#1B5A80", "#628172", "#8B7A5D", "#AFA595"
MASSES = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}
REACH, STRAIGHT = 3.5, 30  # Å from donor to acceptor, and degrees off the line
LOST, OVER = 4.0, 0.1  # Å of RMSD that count as unfolded, averaged over so many ns


def turns(moving: np.ndarray, still: np.ndarray) -> np.ndarray:
    """The rotation that lays each centred set of points on `still`."""
    left, _, right = np.linalg.svd(np.swapaxes(moving, -1, -2) @ still)
    left[..., -1] *= np.sign(np.linalg.det(left @ right))[..., None]
    return left @ right


def centred(points: np.ndarray) -> np.ndarray:
    return points - points.mean(-2, keepdims=True)


@dataclass(frozen=True)
class Run:
    """One run: Å, and a letter of DSSP per frame and residue."""

    places: np.ndarray
    folds: np.ndarray
    heat: np.ndarray  # K
    native: np.ndarray
    names: np.ndarray
    residues: np.ndarray

    def atom(self, name: str, residue: int) -> int:
        return int(np.flatnonzero((self.names == name) & (self.residues == residue))[0])

    @cached_property
    def rmsd(self) -> np.ndarray:
        """Of the alpha carbons, from the structure in the Protein Data Bank."""
        chain = self.names == "CA"
        path, still = centred(self.places[:, chain]), centred(self.native[chain])
        gap = path @ turns(path, still) - still
        return np.sqrt((gap**2).sum(-1).mean(-1))

    @cached_property
    def size(self) -> np.ndarray:
        """Radius of gyration."""
        mass = np.array([MASSES[name[0]] for name in self.names])
        mass = (mass / mass.sum())[:, None]
        middle = (mass * self.places).sum(1, keepdims=True)
        return np.sqrt((mass * (self.places - middle) ** 2).sum((1, 2)))

    @cached_property
    def bonds(self) -> np.ndarray:
        """Hydrogen bonds between the N-H and C=O of the backbone."""
        given = [r for r in np.unique(self.residues[self.names == "H"]) if r > 1]
        taken = np.flatnonzero(np.isin(self.names, ("O", "OC1", "OC2")))
        total = np.zeros(len(self.places), int)
        for residue in given:
            donor = self.places[:, self.atom("N", residue)][:, None]
            arm = self.places[:, self.atom("H", residue)][:, None] - donor
            far = self.places[:, taken] - donor
            length = np.linalg.norm(far, axis=-1)
            across = (arm * far).sum(-1) / length / np.linalg.norm(arm, axis=-1)
            other = self.residues[taken] != residue
            straight = across > np.cos(np.radians(STRAIGHT))
            total += ((length <= REACH) & straight & other).sum(-1)
        return total

    @cached_property
    def kinds(self) -> np.ndarray:
        """Index in KINDS of each residue in each frame."""
        kinds = np.full(self.folds.shape, len(LETTERS))
        for index, letters in enumerate(LETTERS):
            kinds[np.isin(self.folds, list(letters))] = index
        return kinds

    def ends(self) -> list[tuple[float, float]]:
        """Helix (α and 3₁₀) in %, bonds, RMSD and size, first and last JUMP ns."""
        part = round(1000 * JUMP / FRAME)
        helix = 100 * (self.kinds <= KINDS.index("hélice 3₁₀")).mean(1)
        rows = helix, self.bonds, self.rmsd, self.size
        return [(row[:part].mean(), row[-part:].mean()) for row in rows]


def held(run: Run) -> float:
    """How many ns after the jump the protein first counts as unfolded."""
    wide = round(1000 * OVER / FRAME)
    calm = np.convolve(run.rmsd, np.ones(wide) / wide, "same")
    return np.argmax(calm > LOST) * FRAME / 1000 - JUMP


@lru_cache(maxsize=1)
def runs() -> dict[str, Run]:
    with np.load(DATA) as data:
        shared = (10 * data["native"], data["names"], data["residues"])
        return {
            name: Run(
                10 * data[name].astype(float),
                data[f"{name}_folds"],
                data[f"{name}_heat"],
                *shared,
            )
            for name in ("cold", "hot")
        }


def time(frame: int) -> float:
    """The ns of the runs that a frame of the reel shows."""
    return END * min(max(frame / (FRAMES - 1), 0), 1)


def moment(frame: int) -> int:
    return round(1000 * time(frame) / FRAME)

"""Two crystal structures of ten base pairs, stood upright on their helix axes.

1FIX is an RNA:DNA hybrid (Horton and Finzel, 1996) and 1D23 a DNA duplex
(Grzeskowiak and others, 1991). `python -m animations.helix_data` fetches them
from the Protein Data Bank.
"""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path("media/helix")
SOURCE = "https://files.rcsb.org/download/{}.pdb"
HYBRID, DUPLEX = "1FIX", "1D23"
BACKBONE = {"P", "OP1", "OP2", "OP3", "O1P", "O2P"}  # and every atom with a prime


@dataclass(frozen=True)
class Helix:
    places: np.ndarray  # Å, (atoms, 3), the axis along z and the middle at 0
    names: np.ndarray
    strand: np.ndarray  # 0 or 1
    step: np.ndarray  # place of the nucleotide along its strand
    spine: np.ndarray  # whether the atom is of the sugar or the phosphate


def read(path: Path) -> Helix:
    places, names, strands, steps = [], [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("ATOM") and line[16] in " A" and line[76:78].strip() != "H":
            places.append([float(line[k : k + 8]) for k in (30, 38, 46)])
            names.append(line[12:16].strip().replace("*", "'"))
            strands.append(line[21])
            steps.append(int(line[22:26]))
    names, strands, steps = np.array(names), np.array(strands), np.array(steps)
    strand = np.searchsorted(np.unique(strands), strands)
    for one in (0, 1):
        steps[strand == one] -= steps[strand == one].min()
    spine = np.array([name in BACKBONE or "'" in name for name in names])
    return Helix(upright(np.array(places), names, strand), names, strand, steps, spine)


def upright(places: np.ndarray, names: np.ndarray, strand: np.ndarray) -> np.ndarray:
    """Stand the helix on z, the first strand going up."""
    sugars = [places[(names == "C1'") & (strand == one)] for one in (0, 1)]
    rises = np.concatenate([np.diff(sugars[0], axis=0), -np.diff(sugars[1], axis=0)])
    # Every step climbs the same along the axis and only turns across it.
    _, ways = np.linalg.eigh(np.cov(rises.T))
    axis = ways[:, 0] * np.sign(ways[:, 0] @ rises.mean(0))
    side = np.cross(axis, (1, 0, 0) if abs(axis[0]) < 0.9 else (0, 1, 0))
    side /= np.linalg.norm(side)
    frame = np.stack([side, np.cross(axis, side), axis])
    turned = places @ frame.T
    rings = [turned[(names == "C1'") & (strand == one)] for one in (0, 1)]
    middle = np.append(np.mean([centre(ring[:, :2]) for ring in rings], 0), 0)
    middle[2] = np.concatenate(rings)[:, 2].mean()
    return turned - middle


def centre(points: np.ndarray) -> np.ndarray:
    """Centre of the circle that best fits points on a plane."""
    rows = np.c_[2 * points, np.ones(len(points))]
    return np.linalg.lstsq(rows, (points**2).sum(1), rcond=None)[0][:2]


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in (HYBRID, DUPLEX):
        with urllib.request.urlopen(SOURCE.format(name), timeout=60) as page:
            (DATA / f"{name}.pdb").write_bytes(page.read())


if __name__ == "__main__":
    main()

"""What the runs of the duplexes say: twist, minor groove, sugars and potassium."""

from pathlib import Path

import numpy as np

from animations.helix_data import upright

DATA = Path("media/duplex")
PAIRS = 10
BASES = slice(1, PAIRS - 1)  # the pairs at the ends open and close
ACROSS = 3  # steps to the phosphate that faces another over the minor groove
PHOSPHATE = 5.8  # Å, two radii of a phosphate
NEAR = 4.0  # Å from phosphorus to a potassium that touches it
RING = ("C4'", "O4'", "C1'", "C2'", "C3'")
NORTH, SOUTH = (0, 36), (144, 180)  # degrees: C3'-endo and C2'-endo
IONS = ("K", "CL")


def fit(places: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn and the middle that lay each set of places on the goal."""
    middle = places.mean(1, keepdims=True)
    left, _, right = np.linalg.svd(
        np.einsum("tni,nj->tij", places - middle, goal - goal.mean(0))
    )
    flip = np.ones((len(places), 3))
    flip[:, 2] = np.sign(np.linalg.det(left @ right))
    return np.einsum("tij,tj,tjk->tik", left, flip, right), middle


class Duplex:
    """A run in Å, with the axis of the duplex on z and the ions around it."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as kept:
            places, self.boxes = kept["places"] / 100, 10 * kept["boxes"]
            name, residue, step = kept["name"], kept["residue"], kept["step"]
            self.every = float(kept["every"])
        solid = ~np.isin(residue, IONS)
        self.name, self.step = name[solid], step[solid]
        self.residue = residue[solid]
        chain = places[:, solid]
        box = self.boxes[:, None, None]
        # The strands are separate molecules, and may lie in different boxes.
        second = self.step >= PAIRS
        apart = chain[:, second].mean(1) - chain[:, ~second].mean(1)
        chain[:, second] -= box * np.round(apart[:, None] / box)

        stiff = np.isin(self.name, ("P", "C1'", *RING))
        start = upright(chain[0], self.name, second.astype(int))
        turn, middle = fit(chain[:, stiff], start[stiff])
        mean = ((chain - middle) @ turn).mean(0)
        goal = upright(mean, self.name, second.astype(int))
        turn, middle = fit(chain[:, stiff], goal[stiff])
        shift = goal[stiff].mean(0)
        self.chain = (chain - middle) @ turn + shift
        self.ions = {}
        for kind in IONS:
            loose = places[:, residue == kind] - middle
            loose -= box * np.round(loose / box)
            self.ions[kind] = loose @ turn + shift

    @property
    def times(self) -> np.ndarray:
        """Nanoseconds since the first place kept."""
        return np.arange(len(self.chain)) * self.every / 1000

    def atoms(self, name: str) -> np.ndarray:
        """Places of one atom of every nucleotide that has it."""
        return self.chain[:, self.name == name]


def twist(duplex: Duplex) -> np.ndarray:
    """Mean turn between neighbouring pairs, in degrees, at each time."""
    sugars = duplex.atoms("C1'")
    reach = (sugars[:, PAIRS:][:, ::-1] - sugars[:, :PAIRS])[:, BASES, :2]
    turns = np.diff(np.arctan2(reach[..., 1], reach[..., 0]), axis=1)
    return np.degrees((turns + np.pi) % (2 * np.pi) - np.pi).mean(1)


def facing() -> list[tuple[int, int]]:
    """Phosphates that face each other over the minor groove.

    They count from 0 along each strand, whose first nucleotide has none.
    """
    pairs = []
    for one in range(1, PAIRS):
        other = PAIRS - 1 - one + ACROSS
        if 1 <= other < PAIRS:
            pairs.append((one - 1, other - 1))
    return pairs


def groove(duplex: Duplex) -> np.ndarray:
    """Mean width of the minor groove in Å, at each time."""
    beads = duplex.atoms("P")
    first, second = beads[:, : PAIRS - 1], beads[:, PAIRS - 1 :]
    one, other = np.array(facing()).T
    return np.linalg.norm(first[:, one] - second[:, other], axis=-1).mean(1) - PHOSPHATE


def torsion(a, b, c, d) -> np.ndarray:
    """Angle in degrees about the bond from b to c."""
    axis = c - b
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    one, other = a - b, d - c
    one = one - (one * axis).sum(-1, keepdims=True) * axis
    other = other - (other * axis).sum(-1, keepdims=True) * axis
    along = (one * other).sum(-1)
    return np.degrees(np.arctan2((np.cross(axis, one) * other).sum(-1), along))


def pucker(duplex: Duplex) -> tuple[np.ndarray, np.ndarray]:
    """Phase and amplitude in degrees of every sugar at each time.

    The definition is that of Altona and Sundaralingam.
    """
    ring = [duplex.atoms(name) for name in RING]
    turns = [torsion(*(ring[(k + j) % 5] for j in range(4))) for k in range(5)]
    up = (turns[4] + turns[1]) - (turns[3] + turns[0])
    side = 2 * turns[2] * (np.sin(np.radians(36)) + np.sin(np.radians(72)))
    phase = np.arctan2(up, side)
    height = np.hypot(up, side) / (2 * (np.sin(np.pi / 5) + np.sin(2 * np.pi / 5)))
    return np.degrees(phase) % 360, height


def share(phase: np.ndarray, span: tuple[float, float]) -> float:
    """Part of the sugars inside a range of phases."""
    return float(((phase >= span[0]) & (phase <= span[1])).mean())


def potassium(duplex: Duplex) -> np.ndarray:
    """Distance from each phosphorus to each potassium, at each time."""
    gap = duplex.atoms("P")[:, :, None] - duplex.ions["K"][:, None]
    return np.linalg.norm(gap, axis=-1)


def radial(duplex: Duplex, edges: np.ndarray) -> np.ndarray:
    """g(r) of potassium around phosphorus, against its mean in the box."""
    gaps = potassium(duplex)
    seen, _ = np.histogram(gaps, edges)
    shells = 4 / 3 * np.pi * np.diff(edges**3)
    even = (duplex.ions["K"].shape[1] / duplex.boxes**3).sum() * gaps.shape[1]
    return seen / (shells * even)


def touching(duplex: Duplex) -> np.ndarray:
    """How many potassium ions touch a phosphate, at each time."""
    return (potassium(duplex) < NEAR).any(1).sum(1)


def spread(values: np.ndarray, blocks: int) -> float:
    """Error of the mean from the scatter of the means of blocks."""
    means = [block.mean() for block in np.array_split(values, blocks)]
    return float(np.std(means, ddof=1) / np.sqrt(blocks))


def cloud(duplex: Duplex, along: np.ndarray, away: np.ndarray) -> np.ndarray:
    """Potassium per volume along the axis and away from it, 1 being the mean."""
    ions = duplex.ions["K"]
    seen, _, _ = np.histogram2d(
        ions[..., 2].ravel(), np.hypot(*ions[..., :2].T).T.ravel(), (along, away)
    )
    rooms = np.diff(along)[:, None] * np.pi * np.diff(away**2)
    return seen / rooms / (ions.shape[1] / duplex.boxes**3).sum()

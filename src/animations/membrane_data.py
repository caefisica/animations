"""The simulated membrane as balls to draw, repeated past the edges of the page."""

from pathlib import Path

import numpy as np

DATA = Path("media/membrane/membrane.npz")
FRAMES = 450
CALM = 3  # looks averaged on each side, against the jitter of the heat
ACROSS, DEEP = range(-2, 3), range(5)  # copies of the box
FRONT = 34.0  # Å from the axis of the nearest channel to the cut
HEAD, TAIL, BEAD = 2.7, 1.75, 1.75  # Å
HEADS = {"N", "P", "C2", "O22", "O32"}  # what is drawn of the head of a lipid
WHITE = (0.66, 0.66, 0.68)
SATURATED, UNSATURATED = (0.47, 0.47, 0.66), (0.17, 0.075, 0.55)
PINK, VIOLET = (0.7, 0.22, 0.52), (0.52, 0.2, 0.6)


def calm(paths: np.ndarray, reach: int) -> np.ndarray:
    """Running mean along the first axis, over what there is near the ends."""
    total = np.cumsum(np.concatenate([np.zeros_like(paths[:1]), paths]), axis=0)
    place = np.arange(len(paths))
    start = np.maximum(place - reach, 0)
    stop = np.minimum(place + reach + 1, len(paths))
    count = (stop - start).reshape(-1, *[1] * (paths.ndim - 1))
    return (total[stop] - total[start]) / count


def looks(lipid: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radius and colour of each atom.

    The names of the lipid count the carbons of its tails: C22 to C218 in the
    unsaturated one and C32 to C316 in the saturated one.
    """
    sizes = np.where(lipid, HEAD, BEAD)
    polar = np.array([name[0] in "NO" for name in names])
    tints = np.where(polar[:, None], VIOLET, PINK)
    tints[lipid] = WHITE
    for first, colour in (("2", UNSATURATED), ("3", SATURATED)):
        tail = lipid & np.array(
            [
                name[0] == "C" and name[1:2] == first and name[2:] not in ("", "1")
                for name in names
            ]
        )
        tints[tail], sizes[tail] = colour, TAIL
    return sizes, tints


class Membrane:
    """The run in Å, with the first channel at the origin."""

    def __init__(self, path: Path = DATA) -> None:
        with np.load(path) as kept:
            places = kept["places"] / 100
            self.boxes = 10 * kept["boxes"]
            lipid, residue, names = kept["lipid"], kept["residue"], kept["name"]
        self.sizes, self.tints = looks(lipid, names)
        tail = lipid & (self.sizes == TAIL)
        self.drawn = ~lipid | tail | np.isin(names, list(HEADS))
        _, self.body = np.unique(np.where(lipid, residue, -1), return_inverse=True)
        half = np.flatnonzero(~lipid)
        half = half[len(half) // 2 :]
        apart = places[:, half].mean(1) - places[:, np.flatnonzero(~lipid)[0]]
        # The two chains of the channel are separate molecules to the simulation.
        places[:, half] -= (self.boxes * np.round(apart / self.boxes))[:, None]
        middle = places[:, ~lipid].mean(1, keepdims=True)
        self.places = calm(places - middle, CALM).astype(np.float32)
        self.count = np.bincount(self.body)

    def at(self, frame: int) -> np.ndarray:
        """Every atom, each molecule in the box around the channel."""
        now = round(frame * (len(self.places) - 1) / (FRAMES - 1))
        places, box = self.places[now], self.boxes[now]
        middle = np.stack(
            [np.bincount(self.body, axis) / self.count for axis in places.T], -1
        )
        return places - (box * np.round(middle / box))[self.body]

    def balls(self, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Places, radii and colours of everything behind the cut."""
        now = round(frame * (len(self.places) - 1) / (FRAMES - 1))
        places, box = self.at(frame), self.boxes[now]
        depth = (np.bincount(self.body, places[:, 1]) / self.count)[self.body]
        spots, chosen = [], []
        for row in DEEP:
            kept = np.flatnonzero(self.drawn & (depth + row * box[1] > -FRONT))
            for column in ACROSS:
                spots.append(places[kept] + (column * box[0], row * box[1], 0))
                chosen.append(kept)
        chosen = np.concatenate(chosen)
        return np.concatenate(spots), self.sizes[chosen], self.tints[chosen]

"""What the runs of `animations.tube_sim` show: rows of water, turns and crossings."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.tube_sim import LOOK, RADIUS

DATA = Path("media/tube")
SURE = 0.5  # a row points one way once its mean cosine passes this
REACH = 0.21  # ns shown on each side of a turn
SPAN = 1.07  # ns of each short run on its chart
BOND = 0.0957  # nm, from the oxygen to a hydrogen


@dataclass(frozen=True)
class Run:
    times: np.ndarray  # ps, of the saved molecules
    sites: np.ndarray  # pm, (frames, molecules, 3, 3)
    boxes: np.ndarray  # nm
    inside: np.ndarray  # molecules in the tube, every LOOK after `fill`
    slant: np.ndarray  # their mean cosine with the axis
    crossed: np.ndarray  # molecules that went all the way through
    fill: float  # ps before the looks start

    def water(self, time: float) -> np.ndarray:
        """Molecules in nm at a time in ps, between the two nearest frames."""
        after = int(np.clip(np.searchsorted(self.times, time), 1, len(self.times) - 1))
        early, late = self.times[after - 1 : after + 1]
        part = float(np.clip((time - early) / (late - early), 0, 1))
        a, b = (self.sites[i].astype(float) / 1000 for i in (after - 1, after))
        step = b - a
        jumped = np.abs(step[:, 0]).max(1) > self.boxes[after].min() / 2
        step[jumped] = 0
        water = a + part * step
        # A molecule that turns between the two frames keeps the length of its bonds.
        arms = water[:, 1:] - water[:, :1]
        arms *= BOND / np.linalg.norm(arms, axis=-1, keepdims=True)
        return np.concatenate([water[:, :1], water[:, :1] + arms], axis=1)

    @property
    def clock(self) -> np.ndarray:
        """Time in ns of each look."""
        return (self.fill + LOOK * np.arange(1, len(self.inside) + 1)) / 1000


@lru_cache(maxsize=8)
def run(name: str) -> Run:
    with np.load(DATA / f"{name}.npz") as saved:
        return Run(**{field: saved[field] for field in Run.__dataclass_fields__})


def short(strength: float) -> Run:
    return run(f"short-{strength:.2f}")


def within(water: np.ndarray, end: float) -> np.ndarray:
    """Which molecules are in a tube that reaches `end` nm from its middle."""
    oxygens = water[:, 0]
    return (np.hypot(*oxygens.T[:2]) < RADIUS) & (np.abs(oxygens[:, 2]) < end)


def turns(slant: np.ndarray) -> np.ndarray:
    """Looks at which the row has just turned over."""
    sure = np.flatnonzero(np.abs(np.nan_to_num(slant)) > SURE)
    way = np.sign(slant[sure])
    changes = np.flatnonzero(way[1:] != way[:-1])
    return np.array(
        [
            before + np.argmax(np.sign(slant[before : after + 1]) == way[i + 1])
            for i in changes
            for before, after in [sure[i : i + 2]]
        ],
        int,
    )


@lru_cache(maxsize=1)
def turned() -> float:
    """Time in ns of the turn with the calmest row around it."""
    now = run("long")
    reach = round(1000 * REACH / LOOK)
    calm = {}
    for look in turns(now.slant):
        around = np.abs(
            np.nan_to_num(now.slant[max(look - 2 * reach, 0) : look + reach])
        )
        if look >= 2 * reach and look + reach < len(now.slant):
            calm[int(look)] = float(around.mean())
    return float(now.clock[max(calm, key=lambda look: calm[look])])


@dataclass(frozen=True)
class Passage:
    row: float  # mean number of molecules inside
    empty: float  # share of the time without any
    rate: float  # crossings per ns


def passage(now: Run) -> Passage:
    length = LOOK * len(now.inside) / 1000
    return Passage(
        float(now.inside.mean()),
        float((now.inside == 0).mean()),
        float(now.crossed.sum() / length),
    )


@lru_cache(maxsize=8)
def window(strength: float) -> int:
    """First look of the stretch of SPAN that best stands for a whole short run."""
    now = short(strength)
    wide = round(1000 * SPAN / LOOK)
    whole = passage(now)

    def means(values: np.ndarray) -> np.ndarray:
        total = np.concatenate([[0], np.cumsum(values)])
        return (total[wide:] - total[:-wide]) / wide

    miss = np.abs(means(now.inside) - whole.row) / 5
    miss += np.abs(means(now.inside == 0) - whole.empty)
    return int(miss[::10].argmin() * 10)

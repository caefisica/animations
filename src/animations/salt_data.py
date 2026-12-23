"""What the dissolving crystal of `animations.salt_sim` shows, ion by ion."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.salt_sim import SIDE, crystal

DATA = Path("media/salt/salt.npz")
NEAR = 0.38  # nm, ions and water this close to an ion are its neighbours
GONE_FOR = 20.0  # ps an ion stays apart before it counts as dissolved
KINDS = ("esquina", "arista", "cara", "interior")

_, SODIUM = crystal()


@lru_cache(maxsize=1)
def kinds() -> np.ndarray:
    """Index in KINDS of each ion, from its place in the crystal."""
    grid = np.stack(np.meshgrid(*3 * [np.arange(SIDE)], indexing="ij"), -1)
    on_face = (grid == 0) | (grid == SIDE - 1)
    return 3 - on_face.reshape(-1, 3).sum(1)


@dataclass(frozen=True)
class Run:
    times: np.ndarray  # ps
    paths: np.ndarray  # nm, (frames, ions, 3)
    boxes: np.ndarray
    wet: np.ndarray  # frames that hold water
    ends: np.ndarray
    water: np.ndarray  # O, H, H of each saved molecule

    def middle(self, frame: int) -> np.ndarray:
        return np.median(self.paths[frame][kinds() == 3], axis=0)

    def around(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Ions and water in the box centred on the crystal."""
        box, middle = self.boxes[frame], self.middle(frame)
        ions = self.paths[frame] - middle
        ions = ions - box * np.round(ions / box)
        turn = int(np.searchsorted(self.wet, frame))
        start = self.ends[turn - 1] if turn else 0
        water = self.water[start : self.ends[turn]] - middle
        return ions, water - box * np.round(water[:, :1] / box)

    def frame(self, time: float, wet: bool = True) -> int:
        """The saved frame nearest to a time in ps."""
        choices = self.wet if wet else np.arange(len(self.times))
        return int(choices[np.abs(self.times[choices] - time).argmin()])


@lru_cache(maxsize=1)
def run() -> Run:
    with np.load(DATA) as saved:
        return Run(**{name: saved[name] for name in Run.__dataclass_fields__})


def touching(paths: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Which sodium touches which chloride, (frames, sodium, chloride)."""
    gap = paths[:, SODIUM][:, :, None] - paths[:, ~SODIUM][:, None]
    box = boxes[:, None, None]
    gap -= box * np.round(gap / box)
    return (gap**2).sum(-1) < NEAR**2


def attached(touch: np.ndarray, seed: int) -> np.ndarray:
    """Ions joined to the crystal, found by growing it from one inner sodium."""
    sodium = np.zeros(touch.shape[:2], bool)
    sodium[:, seed] = True
    count = 0
    while (now := int(sodium.sum())) != count:
        count = now
        chloride = (touch & sodium[:, :, None]).any(1)
        sodium |= (touch & chloride[:, None]).any(2)
    joined = np.zeros((len(touch), len(SODIUM)), bool)
    joined[:, SODIUM], joined[:, ~SODIUM] = sodium, chloride
    return joined


@lru_cache(maxsize=1)
def exits() -> np.ndarray:
    """When each ion leaves the crystal for good, in ps; infinite if it stays."""
    now = run()
    last = now.paths[-1]
    inner = np.flatnonzero((kinds() == 3) & SODIUM)
    seed = inner[np.linalg.norm(last[inner] - now.middle(-1), axis=1).argmin()]
    seed = int(np.flatnonzero(np.flatnonzero(SODIUM) == seed)[0])
    joined = np.concatenate(
        [
            attached(touching(now.paths[i : i + 200], now.boxes[i : i + 200]), seed)
            for i in range(0, len(now.times), 200)
        ]
    )
    left = np.full(len(SODIUM), np.inf)
    for ion, held in enumerate(joined.T):
        changes = np.flatnonzero(np.diff(held.astype(int), prepend=1, append=1))
        for start, stop in changes.reshape(-1, 2):
            until = now.times[stop] if stop < len(held) else np.inf
            if until - now.times[start] >= GONE_FOR:
                left[ion] = now.times[start]
                break
    return left


def first() -> int:
    """The ion that leaves first."""
    return int(exits().argmin())


@lru_cache(maxsize=1)
def company() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times, and the ions and the waters next to the first ion that leaves."""
    now, ion = run(), first()
    frames = now.wet[now.times[now.wet] <= 500]
    ions, waters = [], []
    for frame in frames:
        places, water = now.around(frame)
        box = now.boxes[frame]
        gap = places[SODIUM != SODIUM[ion]] - places[ion]
        ions.append(near(gap, box).sum())
        waters.append(near(water[:, 0] - places[ion], box).sum())
    return now.times[frames], np.array(ions), np.array(waters)


def near(gap: np.ndarray, box: np.ndarray, reach: float = NEAR) -> np.ndarray:
    gap = gap - box * np.round(gap / box)
    return (gap**2).sum(-1) < reach**2


def dissolved(times: np.ndarray) -> np.ndarray:
    """Share of each kind that has left at the given times, (times, kinds)."""
    left = exits()[None] <= np.asarray(times)[:, None]
    return np.stack([left[:, kinds() == k].mean(1) for k in range(4)], 1)

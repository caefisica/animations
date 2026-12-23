"""What the simulated drops give: their mean shape and their contact angle."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from animations.drop_sim import KEEP, STRENGTHS, WELL

FOLDER = Path("media/drop")
WALL = WELL[0]  # nm, where the graphite starts to push the water back
CONTACT = 0.5  # nm, molecules below it touch the wall
SETTLED = 4000  # ps
ACROSS, UP = np.linspace(0, 4.5, 46), np.linspace(0, 4.2, 85)  # nm
SPREAD = 1.5  # strength from which the drop becomes a film


class Shape(NamedTuple):
    density: np.ndarray  # kg/m³, by distance to the axis and height
    edge: np.ndarray  # (distance, height) where it falls to half
    radius: float
    middle: float  # height of the centre of the circle

    def angle(self, wall: float = WALL) -> float:
        """Contact angle in degrees."""
        return float(np.degrees(np.arccos((wall - self.middle) / self.radius)))


@lru_cache(maxsize=8)
def run(strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Molecules of every frame, whole and with the drop at the origin, and the box."""
    with np.load(FOLDER / f"drop-{strength:.2f}.npz") as data:
        paths, box = data["paths"], data["box"]
    middles = centre(paths[:, :, 0], box) if strength < SPREAD else box[:2] / 2
    moved = paths[:, :, 0, :2] - np.reshape(middles, (-1, 1, 2))
    moved -= box[:2] * np.round(moved / box[:2])
    paths = paths - paths[:, :, :1] * (1, 1, 0)
    paths[..., :2] += moved[:, :, None]
    return paths.astype(np.float32), box


def centre(oxygens: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Middle of the drop in x and y, also when it crosses the walls of the box."""
    turns = np.exp(2j * np.pi * oxygens[..., :2] / box[:2]).mean(1)
    return np.angle(turns) / (2 * np.pi) * box[:2]


@lru_cache(maxsize=8)
def shape(strength: float) -> Shape:
    paths, _ = run(strength)
    oxygens = paths[round(SETTLED / KEEP) :, :, 0]
    far = np.hypot(oxygens[..., 0], oxygens[..., 1])
    counts = np.histogram2d(far.ravel(), oxygens[..., 2].ravel(), (ACROSS, UP))[0]
    rings = np.pi * np.diff(ACROSS**2)[:, None] * np.diff(UP)
    density = counts / len(oxygens) / rings * 18.0153 / 602.214 * 1000
    return Shape(density, *fitted(density))


def fitted(density: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Points at half the density of the liquid, and a circle centred on the axis."""
    far, high = ((line[1:] + line[:-1]) / 2 for line in (ACROSS, UP))
    inside = (high > 0.9) & (high < 1.7)
    half = density[far < 1.2][:, inside].mean() / 2
    edge = []
    for level, row in zip(high, density.T, strict=True):
        above = np.flatnonzero(row > half)
        # Near the axis the rings hold too few molecules, and near the wall
        # the water is layered.
        if level > 0.8 and len(above) and 0 < above[-1] < len(far) - 1:
            i = above[-1]
            share = (row[i] - half) / (row[i] - row[i + 1])
            edge.append((far[i] + share * (far[i + 1] - far[i]), level))
    edge = np.array([point for point in edge if point[0] > 0.5])
    # r² + z² = 2 z m + (R² - m²), linear in m and in what is left.
    known = np.column_stack([2 * edge[:, 1], np.ones(len(edge))])
    middle, rest = np.linalg.lstsq(known, (edge**2).sum(1), rcond=None)[0]
    return edge, float(np.sqrt(rest + middle**2)), float(middle)


@lru_cache(maxsize=1)
def trend() -> tuple[float, float]:
    """Slope and start of the line through the cosines of the drops."""
    drops = [s for s in STRENGTHS if s < SPREAD]
    cosines = [np.cos(np.radians(shape(s).angle())) for s in drops]
    slope, start = np.polyfit(drops, cosines, 1)
    return float(slope), float(start)

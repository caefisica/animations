"""The solid picture of the nanotube reel: the tube, the water in it and around it."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from animations.canvas import LIGHT, WIDTH, Camera, Canvas
from animations.marks import smooth
from animations.tube_data import within
from animations.tube_sim import tube

LENS = 11.0  # nm from the eye to the tube
AIM = -1.0  # nm up the axis, where the eye looks
CARBON, OXYGEN, HYDROGEN = (
    np.array(color, float)
    for color in ((150, 160, 170), (124, 150, 206), (216, 224, 232))
)
UP, DOWN = np.array([244, 48, 108.0]), np.array([246, 168, 40.0])
MIDST, RIM = np.array([84, 94, 104.0]), np.array([50, 58, 67.0])
HAZE = np.array([112, 126, 160.0])
BESIDE, BEYOND, THICK = 1.0, 0.95, 0.6  # nm, the sharp water at each mouth
LIFT = np.array([0, 0, 0.5])  # nm toward the eye, so the wall never hides the row


@dataclass(frozen=True)
class Shot:
    scale: float  # px per nm
    centre: float  # page y of the middle of the tube
    turn: float  # radians, 0 upright and pi / 2 lying down
    top: int  # rows of the page the picture covers
    bottom: int


class Dark(Canvas):
    """Shaded balls and rods without outlines over a dark ground."""

    def __init__(self, shot: Shot, ground: np.ndarray) -> None:
        camera = Camera(0, shot.scale, shot.centre, 0)
        super().__init__(camera, 1, shot.top, shot.bottom - shot.top)
        self.outline = 0
        self.colour[:] = ground.repeat(2, 0).repeat(2, 1)

    def put(self, at, inside, depth, normal, colour) -> None:
        seen = inside & (depth > self.depth[at])
        if normal is None or not seen.any():
            return
        depth = depth[seen]
        facing = sum(p[seen] * way for p, way in zip(normal, LIGHT, strict=True))
        facing = np.clip(facing, 0, 1)
        lit = colour * (0.3 + 0.7 * facing)[:, None]
        lit += 0.35 * facing[:, None] ** 24 * (255 - lit)
        far = 0.42 * np.clip((0.3 - depth) / 1.1, 0, 1)
        lit += far[:, None] * (MIDST - lit)
        self.depth[at][seen] = depth
        self.colour[at][seen] = lit


@lru_cache(maxsize=2)
def frame_of(cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Carbons and the pairs that are bonded."""
    carbons = tube(cells)
    gap = np.linalg.norm(carbons[:, None] - carbons[None], axis=-1)
    pairs = np.argwhere(np.triu(gap < 0.16, 1))
    return carbons, pairs


def seen_from(points: np.ndarray, turn: float) -> tuple[np.ndarray, np.ndarray]:
    """Points as (right, up, near) after the perspective, and how much they grow."""
    x, y, z = np.moveaxis(points, -1, 0)
    grow = LENS / (LENS + y)
    x, z = x * grow, AIM + (z - AIM) * grow
    cos, sin = np.cos(turn), np.sin(turn)
    return np.stack([cos * x - sin * z, sin * x + cos * z, -y], -1), grow


def spread(count: np.ndarray, blur: float) -> np.ndarray:
    """Gaussian blur of a grid, `blur` cells wide."""
    reach = np.arange(-int(3 * blur) - 1, int(3 * blur) + 2)
    bell = np.exp(-((reach / blur) ** 2) / 2)
    bell /= bell.sum()
    for axis in (0, 1):
        count = np.apply_along_axis(np.convolve, axis, count, bell, "same")
    return count


def ground(water: np.ndarray, box: np.ndarray, shot: Shot) -> np.ndarray:
    """The blurred water behind, lit in the middle."""
    oxygens = water[:, 0]
    images = [oxygens + box * (i, 0, k) for i in (-1, 0, 1) for k in (-1, 0, 1)]
    behind = np.concatenate(images)
    behind = behind[(behind[:, 1] > 0.55) & (behind[:, 1] < 1.8)]
    at, _ = seen_from(behind, shot.turn)
    height = shot.bottom - shot.top
    columns = 540 + shot.scale * at[:, 0]
    rows = shot.centre - shot.top - shot.scale * at[:, 1]
    count, _, _ = np.histogram2d(
        rows, columns, (height // 4, WIDTH // 4), ((0, height), (0, WIDTH))
    )
    blur = 0.05 * shot.scale / 4
    level = 2 * np.pi * blur**2 * spread(count, blur)
    level = np.asarray(
        Image.fromarray(level.astype(np.float32)).resize(
            (WIDTH, height), Image.Resampling.BICUBIC
        )
    )
    cloud = np.clip((level - 0.4) / 0.9, 0, 1)
    down, right = np.mgrid[:height, :WIDTH]
    x = (right - 540) / shot.scale
    y = (shot.centre - shot.top - down) / shot.scale
    cos, sin = np.cos(shot.turn), np.sin(shot.turn)
    across, along = cos * x + sin * y, cos * y - sin * x
    away = np.clip(np.hypot(across / 2.9, along / 4.9), 0, 1)[..., None]
    lit = MIDST + away**1.8 * (RIM - MIDST)
    edge = np.clip((1.05 - away) / 0.45, 0, 1)
    return lit + 0.55 * edge * cloud[..., None] * (HAZE - lit)


def picture(water: np.ndarray, box: np.ndarray, cells: int, shot: Shot) -> np.ndarray:
    """The rows of the page from `shot.top` to `shot.bottom`."""
    canvas = Dark(shot, ground(water, box, shot))
    carbons, pairs = frame_of(cells)
    end = carbons[:, 2].max()
    at, grow = seen_from(carbons, shot.turn)
    for a, b in pairs:
        canvas.rod(at[a], at[b], 0.018 * grow[a], CARBON, outlined=False)
    for centre, size in zip(at, grow, strict=True):
        canvas.ball(centre, 0.043 * size, CARBON)
    rows = within(water, end)
    x, y, z = water[:, 0].T
    mouth = (np.abs(x) < max(BESIDE, 1.45 - 0.2 * end)) & (np.abs(y) < THICK)
    mouth &= (np.abs(z) > end - 0.05) & (np.abs(z) < end + BEYOND) & ~rows
    for molecule, inner in [
        *((one, False) for one in water[mouth]),
        *((one, True) for one in water[rows]),
    ]:
        way = molecule[1, 2] + molecule[2, 2] - 2 * molecule[0, 2]
        color = (UP if way > 0 else DOWN) if inner else OXYGEN
        size = 1.25 if inner else 1.0
        sites, grown = seen_from(molecule, shot.turn)
        if inner:
            sites = sites + LIFT
        for hydrogen in sites[1:]:
            canvas.rod(sites[0], hydrogen, 0.013 * size, HYDROGEN, outlined=False)
            canvas.ball(hydrogen, 0.024 * size * grown[0], HYDROGEN)
        canvas.ball(sites[0], 0.047 * size * grown[0], color)
    return canvas.strip()


def cover(shot: Shot, half: tuple[float, float]) -> np.ndarray:
    """How much of each pixel a sheet of half sides (across, along) in px covers."""
    down, right = np.mgrid[shot.top : shot.bottom, :WIDTH] + 0.5
    x, y = right - 540, shot.centre - down
    cos, sin = np.cos(shot.turn), np.sin(shot.turn)
    across, along = cos * x + sin * y, cos * y - sin * x
    inside = np.minimum(half[0] - np.abs(across), half[1] - np.abs(along))
    return np.clip(inside + 0.5, 0, 1)[..., None]


def eased(frame: float, start: float, stop: float) -> float:
    return smooth((frame - start) / (stop - start))

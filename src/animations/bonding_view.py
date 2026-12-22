"""The atoms, the clouds and the crystals of the bonding reel.

Times in this module are frames and lengths on the page are pixels.
"""

from functools import lru_cache
from itertools import pairwise

import numpy as np

from animations import bonding_sim as sim
from animations.bravais_view import UNIT, page, path
from animations.canvas import LIGHT, PAPER, Camera, Canvas, between

CUTS = 241, 599.5, 757.5, 975  # between the scenes

STEEL = np.array([150, 156, 164])
RED, BLUE = np.array([218, 84, 76]), np.array([66, 108, 184])
SODIUM, CHLORINE = np.array([222, 219, 226]), np.array([84, 90, 98])
CLOUD = np.array([182, 184, 190])
NUCLEI = np.array([84, 86, 90]), np.array([142, 144, 150])
SPRING = np.array([216, 70, 62])
ARGON, CARBON = np.array([156, 166, 177]), np.array([72, 75, 82])
BOND = np.array([214, 48, 40])


def on_page(x: float, y: float, depth: float = 0) -> np.ndarray:
    """A point of view space, for a scene without a camera angle."""
    return np.array([(x - 540) / UNIT, (960 - y) / UNIT, depth])


# Two atoms that swing about their equilibrium distance.

PAIR_Y, PAIR_RADIUS, ARROW_Y = 815, 91, 663
REST = 89.5
HALF = np.array([
    270, 268, 262, 252.5, 240, 225, 208, 190.5, 172.5, 155, 138, 123, 110, 99.5, 93,
    90, 98.5, 116, 122.5, 116, 103, 87.5, 74, 66, 66, 72, 83, 95, 104, 109, 109, 101,
    93, 84, 77, 75, 77, 82,
])  # fmt: skip
HALF_AT = np.r_[10, 20, np.arange(26, 237, 6)]


def half(frame: float) -> float:
    """Half the distance between the atoms."""
    return path(frame, HALF_AT, HALF)


def force(frame: float) -> float:
    """Length of the arrows, positive when the atoms attract."""
    grown = between(frame, 58, 77) * (1 - between(frame, 226, 233))
    away = half(frame) - REST
    return 4.7 * grown * away * (1 if away > 0 else 1.15)


def pair(frame: float) -> np.ndarray:
    canvas = page(0, 0, 100)
    away, length = half(frame), force(frame)
    for side, start in ((-1, 1), (1, 10)):
        x = 540 + 1.5 * side * away
        size = between(frame, start, start + 17)
        canvas.ball(on_page(x, PAIR_Y, 40), size * PAIR_RADIUS / UNIT, STEEL)
        if abs(length) < 6:
            continue
        long = abs(length)
        neck = length * (1 - min(0.3, 52 / long))
        colour = RED if length > 0 else BLUE
        tail, neck, tip = (
            on_page(x - side * at, ARROW_Y, 40) for at in (0, neck, length)
        )
        canvas.rod(tail, neck, 8 / UNIT, colour)
        canvas.rod(neck, tip, 21 / UNIT, colour, end_radius=0)
    scene = canvas.strip()
    return scene + between(frame, 235, 240.5) * (PAPER - scene)


# Rock salt, summed by spheres and then by cubes.

FRONT = (
    [241, 250, 262, 272, 290, 303, 310, 330, 340, 350, 362],
    [-0.35, 0.6, 0.62, 1.0, 1.6, 1.95, 2.25, 3.0, 3.25, 3.4, 3.7],
)
SALT_ZOOM = (
    [379, 390, 400, 410, 411, 583, 584, 588, 590, 593, 596],
    [126.5, 109, 75.8, 63.3, 63.3, 63.3, 63.3, 69, 77.5, 92, 105],
)
SALT_CUT = 447, 474
SALT_GOES = 578, 596


def crystal(
    angle: float, elevation: float, scale: float, zoom: list[float], reach: float
):
    """A canvas whose unit is a distance between neighbours. It rises as it shrinks."""
    out = (zoom[0] - scale) / (zoom[0] - min(zoom))
    centre = 959 + out * (592 - 959)
    camera = Camera(np.radians(angle), scale, centre, np.radians(elevation))
    return Canvas(camera, reach, top=0, height=1920)


def salt(frame: float) -> np.ndarray:
    canvas = crystal(
        34 - 0.125 * (frame - 500), 22, path(frame, *SALT_ZOOM), SALT_ZOOM[1], 4
    )
    points = sim.sites(3)
    radii = np.linalg.norm(points, axis=1)
    size = np.clip((path(frame, *FRONT) - radii) / 0.55 + 0.5, 0, 1)
    size = size * size * (3 - 2 * size)
    size[np.abs(points).max(axis=1) > 2] *= 1 - between(frame, *SALT_CUT)
    size *= 1 - between(frame, *SALT_GOES)
    for point, view, grown in zip(
        points, canvas.camera.view(points), size, strict=True
    ):
        chlorine = point.sum() % 2
        colour, radius = (CHLORINE, 0.48) if chlorine else (SODIUM, 0.27)
        canvas.ball(view, radius * grown, colour)
    return canvas.strip()


# Two argon atoms: each cloud swings about its nucleus. Frame pixels of a
# 720-wide page, every third frame from 604.

CLOUD_FRAMES = np.arange(604, 755, 3)
CLOUD_RADIUS = 112
# fmt: off
LEFT_CLOUD = np.array([
    [128, 125, 104, 90, 92, 112, 130, 131, 114, 94, 88, 103, 124, 135, 125, 103, 88, 97,
     123, 148, 156, 148, 139, 148, 175, 206, 222, 220, 209, 203, 208, 223, 239, 252, 256,
     249, 234, 218, 211, 216, 231, 248, 257, 254, 240, 223, 213, 214, 226, 243, 256],
    [579, 590, 589, 578, 564, 553, 551, 559, 573, 585, 589, 584, 573, 562, 559, 565, 575,
     585, 587, 581, 571, 563, 561, 568, 578, 585, 585, 580, 573, 569, 568, 571, 573, 574,
     573, 573, 574, 575, 576, 575, 575, 574, 574, 574, 575, 576, 576, 577, 577, 576, 576],
], float)
RIGHT_CLOUD = np.array([
    [607, 625, 632, 623, 604, 588, 587, 601, 621, 632, 628, 610, 591, 585, 594, 614, 629,
     626, 607, 581, 561, 556, 561, 566, 561, 545, 524, 505, 491, 481, 477, 480, 490, 503,
     508, 502, 486, 470, 463, 468, 483, 499, 508, 505, 491, 474, 464, 464, 475, 490, 503],
    [580, 562, 550, 556, 571, 578, 570, 555, 550, 561, 578, 583, 569, 549, 540, 552, 572,
     582, 572, 555, 546, 554, 568, 572, 563, 552, 552, 562, 570, 570, 564, 559, 560, 561,
     561, 561, 562, 563, 563, 562, 561, 560, 560, 560, 560, 561, 562, 563, 563, 562, 561],
], float)
NUCLEUS_FRAMES = np.r_[604, 652, np.arange(658, 701, 6), 754]
LEFT_NUCLEUS = np.array([
    [110, 111, 116, 136, 155, 174, 199, 222, 231, 232, 234],
    [569, 574, 575, 575, 576, 577, 575, 574, 576, 576, 577],
], float)
RIGHT_NUCLEUS = np.array([
    [609, 607, 598, 583, 561, 541, 520, 495, 488, 485, 485],
    [567, 562, 561, 561, 562, 561, 562, 565, 565, 562, 562],
], float)
# fmt: on
CLOUDS_COME, CLOUDS_GO = (600, 614), (746, 757)
SPRING_COMES, SPRING_GOES = (686, 703), (743, 757)
TURNS, COIL, WIRE = 6.5, 27, 5


def track(frame: float, frames: np.ndarray, at: np.ndarray) -> tuple[float, float]:
    x, y = (1.5 * path(frame, frames, axis) for axis in at)
    return x, y


def cloud(canvas: Canvas, centre: np.ndarray, radius: float, colour: np.ndarray):
    """A ball one can see through, laid over what is already painted."""
    if radius <= 0:
        return
    at = canvas.window(centre - radius, centre + radius)
    x = (canvas.right[at[1]][None, :] - centre[0]) / radius
    y = (canvas.up[at[0]][:, None] - centre[1]) / radius
    rest = 1 - x**2 - y**2
    facing = np.sqrt(np.maximum(rest, 0))
    lit = np.clip(x * LIGHT[0] + y * LIGHT[1] + facing * LIGHT[2], 0, 1)[..., None]
    shade = colour * (0.8 + 0.25 * lit)
    shade += 0.35 * lit**28 * (255 - shade)
    opacity = 0.72 * np.clip(rest * radius * UNIT / 2, 0, 1)[..., None]
    canvas.colour[at] += opacity * (shade - canvas.colour[at])


def spring(canvas: Canvas, start: np.ndarray, stop: np.ndarray, size: float) -> None:
    """A coil between two points, with straight ends."""
    along = np.linspace(0, 1, 121)
    coil = np.clip((along - 0.08) / 0.84, 0, 1)
    wide = size * COIL / UNIT * np.minimum(1, 12 * np.minimum(coil, 1 - coil))
    way = (stop - start) / np.linalg.norm(stop - start)
    across = np.array([-way[1], way[0], 0])
    turn = 2 * np.pi * TURNS * coil[:, None]
    points = start + along[:, None] * (stop - start)
    points += wide[:, None] * (
        np.cos(turn) * (0.2 * way + [0, 0, 1]) - np.sin(turn) * across
    )
    wire = WIRE * (0.35 + 0.65 * size) / UNIT
    for one, two in pairwise(points):
        canvas.rod(one, two, wire, SPRING)


def clouds(frame: float) -> np.ndarray:
    canvas = page(0, 0, 100)
    size = between(frame, *CLOUDS_COME) * (1 - between(frame, *CLOUDS_GO))
    left = track(frame, CLOUD_FRAMES, LEFT_CLOUD)
    right = track(frame, CLOUD_FRAMES, RIGHT_CLOUD)
    sides = (left, LEFT_NUCLEUS), (right, RIGHT_NUCLEUS)
    for (at, nucleus), colour in zip(sides, NUCLEI, strict=True):
        cloud(canvas, on_page(*at), size * CLOUD_RADIUS / UNIT, CLOUD)
        core = on_page(*track(frame, NUCLEUS_FRAMES, nucleus), 40)
        canvas.ball(core, 17 * size / UNIT, colour)
    coil = between(frame, *SPRING_COMES) * (1 - between(frame, *SPRING_GOES))
    if coil > 0:
        ends = np.array([left, right])
        way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        start, stop = ends + np.outer([1, -1], (CLOUD_RADIUS - 10) * way)
        spring(canvas, on_page(*start, 40), on_page(*stop, 40), coil)
    return canvas.strip()


# The argon crystal, shell by shell.

SHELLS = (757, 766), (770, 780), (779, 786), (784, 791), (789, 797), (793, 803)
ARGON_ZOOM = [802, 804, 808, 812, 816, 821], [180, 174, 152, 122, 100, 94.5]
ARGON_GOES = 954, 971


@lru_cache
def argon_sites() -> tuple[np.ndarray, np.ndarray]:
    """Sites in distances between neighbours, and the shell of each."""
    points = sim.sites(4)
    points = points[points.sum(axis=1) % 2 == 0]
    shell = (points**2).sum(axis=1) // 2
    return points[shell <= 5] / np.sqrt(2), shell[shell <= 5]


def argon(frame: float) -> np.ndarray:
    scale = path(frame, *ARGON_ZOOM)
    canvas = crystal(74 - 0.133 * (frame - 850), 24, scale, ARGON_ZOOM[1], 2.5)
    points, shells = argon_sites()
    gone = 1 - between(frame, *ARGON_GOES)
    for view, shell in zip(canvas.camera.view(points), shells, strict=True):
        canvas.ball(view, 0.475 * gone * between(frame, *SHELLS[shell]), ARGON)
    return canvas.strip()


# Diamond, about the middle of a bond.

DIAMOND_FRONT = (
    [978, 985, 992, 1000, 1008, 1015, 1022, 1030, 1040, 1050, 1060],
    [0.1, 0.55, 0.9, 1.25, 1.7, 2.2, 2.8, 3.5, 4.2, 4.9, 5.5],
)
DIAMOND_ZOOM = [1093, 1100, 1108, 1116], [88, 67, 49, 44]


@lru_cache
def diamond_sites() -> tuple[np.ndarray, np.ndarray]:
    """Sites in bond lengths, and the pairs of neighbours."""
    points = sim.sites(9)
    points = points[points.sum(axis=1) % 2 == 0] / 2
    points = np.concatenate([points, points + 0.25]) - 0.125
    points *= 4 / np.sqrt(3)
    points = points[np.linalg.norm(points, axis=1) < 4.87]
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
    return points, np.argwhere(np.triu(np.abs(gaps - 1) < 1e-6))


def diamond(frame: float) -> np.ndarray:
    scale = path(frame, *DIAMOND_ZOOM)
    canvas = crystal(45.3 - 0.1 * (frame - 1120), 20, scale, DIAMOND_ZOOM[1], 5)
    points, bonds = diamond_sites()
    size = path(frame, *DIAMOND_FRONT) - np.linalg.norm(points, axis=1)
    size = np.clip(size / 0.5 + 0.5, 0, 1)
    size = size * size * (3 - 2 * size)
    view = canvas.camera.view(points)
    for at, grown in zip(view, size, strict=True):
        canvas.ball(at, 0.26 * grown, CARBON)
    for one, two in bonds:
        if grown := min(size[one], size[two]):
            canvas.rod(view[one], view[two], 0.08 * grown, BOND)
    return canvas.strip()


def picture(second: float) -> np.ndarray:
    frame = 30 * second
    scenes = pair, salt, clouds, argon, diamond
    return scenes[np.searchsorted(CUTS, frame, side="right")](frame)

"""The lattices, the cells, the first zone and the crystals of the Bravais reel.

A scene unit is 150 page pixels. Times in this module are frames.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from animations import bravais_sim as sim
from animations.canvas import PAPER, Camera, Canvas, between

UNIT = 150
PIXEL = 1 / UNIT
CUTS = 209, 541, 899  # between the scenes

INK, GREY = np.array([38, 38, 38]), np.array([92, 92, 92])
RED, OCHRE = np.array([166, 40, 28]), np.array([222, 158, 34])
BLUE, PURPLE = np.array([44, 92, 176]), np.array([84, 38, 140])
NAVY, MAUVE = np.array([36, 70, 146]), np.array([124, 84, 98])
SLATE = np.array([104, 98, 116])


def tint(colour: np.ndarray, amount: float) -> np.ndarray:
    return colour + amount * (PAPER - colour)


def path(frame: float, frames: list[float], values: list[float]) -> float:
    """A smooth curve through the values, flat before and after them."""
    slopes = np.gradient(values, frames)
    slopes[[0, -1]] = 0
    at = np.clip(frame, frames[0], frames[-1])
    i = min(np.searchsorted(frames, at, side="right"), len(frames) - 1) - 1
    width = frames[i + 1] - frames[i]
    t = (at - frames[i]) / width
    return (
        (1 + 2 * t) * (1 - t) ** 2 * values[i]
        + t**2 * (3 - 2 * t) * values[i + 1]
        + width * t * (1 - t) * ((1 - t) * slopes[i] - t * slopes[i + 1])
    )


def page(angle: float, elevation: float, reach: float, centre: float = 960) -> Canvas:
    camera = Camera(np.radians(angle), UNIT, centre, np.radians(elevation))
    return Canvas(camera, reach, top=0, height=1920)


# The lattice made of one point and three translations.

VECTORS = np.array([[1.169, -0.712, -0.045], [0.327, -0.2, 1.289], [-0.548, -1.254, 0.208]])  # fmt: skip
VECTOR_COLOURS = RED, OCHRE, BLUE
VECTORS_COME = (17, 36), (65, 78), (105, 114)
LATTICE_ZOOM = (
    [0, 34, 50, 64, 84, 100, 116, 130, 146, 165],
    [2.56, 2.44, 2.23, 1.97, 1.59, 1.37, 1.2, 1.1, 1.03, 1],
)
LATTICE_GOES = 205, 209.5
LATTICE_TILT = 32


def lattice_angle(frame: float) -> float:
    return 0.148 * (139 - frame)


def lattice_growth(frame: float, step: tuple[int, int, int]) -> float:
    """How grown the point is, by the translations it needs."""
    one, two, three = np.abs(step)
    if three:
        start, length = 107 + 7 * three + 0.4 * (one + two), 9
    elif two:
        start, length = 72.5 + 5.5 * two + 0.5 * one, 8
    elif one:
        start, length = 33 + 3 * one, 6
    else:
        start, length = -5, 21
    return between(frame, start, start + length)


def lattice(frame: float) -> np.ndarray:
    size = path(frame, *LATTICE_ZOOM)
    left = 1 - between(frame, *LATTICE_GOES)
    canvas = page(lattice_angle(frame), LATTICE_TILT, 4.6)
    radius = 0.15 * (size / 2.3) ** 0.4 * left
    reach = [range(-n, n + 1) for n in (9, 9, 3)]
    for step in product(*reach):
        if grown := lattice_growth(frame, step):
            at = canvas.camera.view(size * np.array(step) @ VECTORS)
            canvas.ball(at, grown * radius, INK)
    for vector, colour, times in zip(
        VECTORS, VECTOR_COLOURS, VECTORS_COME, strict=True
    ):
        if grown := between(frame, *times) * left:
            head = 0.6 * grown, 0.33 * grown
            tip = canvas.camera.view(grown * size * vector)
            canvas.arrow(np.zeros(3), tip, 0.105 * grown, head, colour)
    return canvas.strip()


def lattice_labels(frame: float) -> list[tuple[str, np.ndarray, float]]:
    camera = Camera(
        np.radians(lattice_angle(frame)), UNIT, 960, np.radians(LATTICE_TILT)
    )
    size = 1.18 * path(frame, *LATTICE_ZOOM)
    left = 1 - between(frame, *LATTICE_GOES)
    return [
        (f"a{i}", camera.page(size * vector), between(frame, *times) * left)
        for i, (vector, times) in enumerate(zip(VECTORS, VECTORS_COME, strict=True), 1)
    ]


# The table of the fourteen cells. Edges are (first, second, up).


@dataclass(frozen=True)
class Cell:
    at: tuple[float, float]  # page pixels
    edges: np.ndarray
    centring: str
    start: float


COLUMNS = {"P": 161, "I": 412.5, "F": 664.5, "C": 915}
ROWS = 285, 517.5, 749, 982.5, 1216.5, 1446, 1680
ROW_STARTS = 222, 245, 266, 287, 308, 329, 350
SYSTEMS = [
    (np.eye(3) * 1.016, "PIF"),
    (np.diag([1, 0.8, 0.8]), "PI"),
    (np.diag([1.016, 0.65, 0.86]), "PIFC"),
    (None, "P"),
    (np.array([[0.933, 0.308, 0.224], [0, 1.008, 0], [0, 0.31, 0.957]]), "P"),
    (np.array([[0.938, -0.378, 0], [0, 0.708, 0], [0, 0, 0.862]]), "PC"),
    (np.array([[0.959, -0.265, 0.189], [0, 0.741, 0], [0, -0.099, 0.886]]), "P"),
]
CELLS = [
    Cell((COLUMNS[centring], y), edges, centring, start + 4.5 * i)
    for (edges, centrings), y, start in zip(SYSTEMS, ROWS, ROW_STARTS, strict=True)
    for i, centring in enumerate(centrings)
]
CHOSEN = CELLS[2]  # the cubic F, which stays for the next scene
PALE = 508, 528
CELLS_GO = 539, 553
CHOSEN_MOVES = 538, 577
CUBE = 4.17  # edge once it fills the page
BOX = np.array(list(product((-0.5, 0.5), repeat=3)))
BOX_EDGES = [
    (i, j) for i, j in combinations(range(8), 2) if np.abs(BOX[i] - BOX[j]).sum() == 1
]


def turn(frame: float) -> float:
    return 33 - 0.9 * (frame - 240)


def prism() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Corners and edges of the hexagonal cell, its axis along the first."""
    around = np.arange(6) * np.pi / 3
    ring = 0.64 * np.column_stack([np.zeros(6), np.cos(around), np.sin(around)])
    corners = np.vstack([ring - [0.5, 0, 0], ring + [0.5, 0, 0]])
    edges = [(i, (i + 1) % 6) for i in range(6)]
    edges += [(i + 6, j + 6) for i, j in edges] + [(i, i + 6) for i in range(6)]
    return corners, edges


def frame_of(cell: Cell) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Corners, edges and the points besides the corners."""
    if cell.edges is None:
        return *prism(), np.array([[-0.5, 0, 0], [0.5, 0, 0]])
    return BOX @ cell.edges, BOX_EDGES, sim.CENTRES[cell.centring] @ cell.edges


def closing(
    canvas: Canvas,
    start: np.ndarray,
    stop: np.ndarray,
    grown: float,
    radius: float,
    colour: np.ndarray,
) -> None:
    """A rod that grows from both ends."""
    if grown >= 1:
        canvas.rod(start, stop, radius, colour)
    elif grown > 0:
        half = (stop - start) * grown / 2
        canvas.rod(start, start + half, radius, colour)
        canvas.rod(stop, stop - half, radius, colour)


def cell(canvas: Canvas, frame: float, cell: Cell) -> None:
    grown = between(frame, cell.start, cell.start + 10)
    pale, left, size = 0.93 * between(frame, *PALE), 1, 1
    x, y = cell.at
    if cell is CHOSEN:
        moved = between(frame, *CHOSEN_MOVES)
        pale, size = 0, 1 + moved * (CUBE / 1.016 - 1)
        x, y = x + moved * (540 - x), y + moved * (960 - y)
        thick = 1 + 0.67 * moved
    else:
        size = left = 1 - between(frame, *CELLS_GO)
        thick = left
    if not grown or not left:
        return
    canvas.reach = 1.25 * size
    offset = np.array([(x - 540) * PIXEL, (960 - y) * PIXEL, 0])
    corners, edges, inner = frame_of(cell)
    corners = canvas.camera.view(size * corners) + offset
    inner = canvas.camera.view(size * inner) + offset
    for i, j in edges:
        closing(
            canvas,
            corners[i],
            corners[j],
            grown,
            0.0165 * thick,
            tint(GREY, 0.25 + 0.45 * pale),
        )
    pop = between(frame, cell.start + 2, cell.start + 14) * thick
    for corner in corners:
        canvas.ball(corner, 0.06 * pop, tint(INK, pale))
    for point in inner:
        canvas.ball(point, 0.067 * pop, tint(RED, pale))


def table(frame: float) -> np.ndarray:
    canvas = page(turn(frame), 18, 1.25)
    for one in CELLS:
        cell(canvas, frame, one)
    return canvas.strip()


# The face-centred cube, its reciprocal lattice and the first zone. Up is y.


def upright(points: np.ndarray) -> np.ndarray:
    """(x, y, z) of the crystal as (first, second, up)."""
    return np.asarray(points, float)[..., [2, 0, 1]]


REAL = upright(sim.CUBIC_F)
REAL_COME = (583, 595), (588, 600), (593, 606)
PRIMITIVE_COMES = 603, 628
WHITENS = 657, 690
REAL_GOES = 701, 708
RECIPROCAL = upright(sim.reciprocal(sim.CUBIC_F) / (2 * np.pi))
RECIPROCAL_COME = (676, 687), (684, 696), (689, 701)
RECIPROCAL_GOES = 776, 790
NEAR_COME, NEAR_GO = (666, 692), (800, 824)
SPOKES_COME, SPOKES_GO = (713, 730), (791, 808)
ZONE_COMES = 746, 789
ZONE_GROWS = 786, 826
ZONE_GOES = 884, 898.5
SCALE = 1.116  # of 2 pi / a
ZONE_SCALE = 2.073
NEAR = np.array([
    point for point in product(range(-2, 3), repeat=3) if len({n % 2 for n in point}) == 1
])  # fmt: skip
POINTS = {"G": (0, 0, 0), "X": (1, 0, 0), "L": (0.5, 0.5, 0.5), "K": (0, 0.75, 0.75)}
POINTS_COME = 832, 840


@lru_cache(maxsize=1)
def zone() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The first zone, its edges in the order they are drawn."""
    vertices, edges = sim.zone()
    left, order, reached = set(edges), [], [0]
    while left:
        at = reached.pop(0)
        for edge in sorted(e for e in left if at in e):
            left.discard(edge)
            other = edge[0] if edge[1] == at else edge[1]
            order.append((at, other))
            reached.append(other)
    return vertices, order


def real_cell(canvas: Canvas, frame: float) -> None:
    left = 1 - between(frame, *REAL_GOES)
    if not left:
        return
    pale = between(frame, *WHITENS)
    canvas.reach = 1.25 * CUBE
    view = canvas.camera.view
    corners = view(CUBE * BOX)
    for i, j in BOX_EDGES:
        canvas.rod(corners[i], corners[j], 0.024 * left, tint(GREY, 0.25 + 0.4 * pale))
    for corner in corners:
        canvas.ball(corner, 0.1 * left, tint(INK, 0.9 * pale))
    for point in view(CUBE * sim.FACES):
        canvas.ball(point, 0.112 * left, tint(RED, 0.88 * pale))
    origin = np.full(3, -0.5)
    if grown := between(frame, *PRIMITIVE_COMES):
        colour = tint(MAUVE, 0.3 * pale)
        for i, j in BOX_EDGES:
            start, stop = ((BOX[n] + 0.5) @ REAL + origin for n in (i, j))
            stop = start + grown * (stop - start)
            canvas.rod(view(CUBE * start), view(CUBE * stop), 0.015 * left, colour)
    for vector, colour, times in zip(REAL, VECTOR_COLOURS, REAL_COME, strict=True):
        if grown := between(frame, *times):
            tip = view(CUBE * (origin + grown * vector))
            head = 0.21 * grown * left, 0.085 * grown * left
            colour = tint(colour, 0.72 * pale)
            canvas.arrow(view(CUBE * origin), tip, 0.038 * left, head, colour)


def near_growth(frame: float, point: np.ndarray) -> float:
    """How grown a point of the reciprocal lattice is. Its nearest go last."""
    far = np.linalg.norm(point)
    start = NEAR_COME[0] + 4 * (far > 1.8) + 6 * (far > 2.1)
    grown = between(frame, start, start + 14)
    return grown * (1 - between(frame, *(NEAR_GO if far < 2.1 else RECIPROCAL_GOES)))


def zone_scale(frame: float) -> float:
    grown = SCALE + (ZONE_SCALE - SCALE) * between(frame, *ZONE_GROWS)
    return grown * (1 - 0.97 * between(frame, *ZONE_GOES))


def reciprocal_lattice(canvas: Canvas, frame: float) -> None:
    size = zone_scale(frame)
    canvas.reach = 2.9 * size
    view = canvas.camera.view
    if grown := between(frame, 641, 650) * (1 - between(frame, 889, 898)):
        canvas.ball(np.zeros(3), 0.1 * grown, tint(PURPLE, 0.1))
    for point in NEAR:
        if point.any() and (grown := near_growth(frame, point)):
            canvas.ball(view(size * point), 0.1 * grown, PURPLE)
        spoke = between(frame, *SPOKES_COME) * (1 - between(frame, *SPOKES_GO))
        if spoke and 0 < np.linalg.norm(point) < 2.1:
            canvas.rod(
                np.zeros(3), view(spoke * size * point), 0.009, tint(SLATE, 0.15)
            )
    edges = between(frame, 657, 680) * (1 - between(frame, *RECIPROCAL_GOES))
    for i, j in BOX_EDGES:
        ends = view(2 * size * BOX[i]), view(2 * size * BOX[j])
        closing(canvas, *ends, edges, 0.014, SLATE)
    for vector, times in zip(RECIPROCAL, RECIPROCAL_COME, strict=True):
        if grown := between(frame, *times) * (1 - between(frame, *RECIPROCAL_GOES)):
            tip = view(grown * size * vector)
            head = 0.22 * grown, 0.085 * grown
            canvas.arrow(np.zeros(3), tip, 0.036 * grown, head, PURPLE)


def first_zone(canvas: Canvas, frame: float) -> None:
    vertices, edges = zone()
    size = zone_scale(frame)
    canvas.reach = 1.55 * size
    at = canvas.camera.view(size * vertices)
    thick = 0.037 * (1 - 0.8 * between(frame, *ZONE_GOES))
    first, last = ZONE_COMES
    for n, (i, j) in enumerate(edges):
        start = first + n / len(edges) * (last - first - 12)
        if grown := between(frame, start, start + 8):
            stop = at[i] + grown * (at[j] - at[i])
            canvas.rod(at[i], stop, thick, NAVY)
            canvas.ball(at[i], thick, NAVY)
            canvas.ball(stop, thick, NAVY)
    if grown := between(frame, *POINTS_COME) * (1 - between(frame, 885, 893)):
        for name in "XLK":
            at = canvas.camera.view(size * np.array(POINTS[name]))
            canvas.ball(at, 0.086 * grown, RED)


def reciprocal_space(frame: float) -> np.ndarray:
    canvas = page(turn(frame), 18, 1.25)
    if frame < CELLS_GO[1]:
        for one in CELLS:
            if one is not CHOSEN:
                cell(canvas, frame, one)
    if frame < CHOSEN_MOVES[1]:
        cell(canvas, frame, CHOSEN)
    else:
        real_cell(canvas, frame)
    reciprocal_lattice(canvas, frame)
    if frame > ZONE_COMES[0]:
        first_zone(canvas, frame)
    return canvas.strip()


def reciprocal_labels(frame: float) -> list[tuple[str, np.ndarray, float]]:
    camera = Camera(np.radians(turn(frame)), UNIT, 960, np.radians(18))
    size = zone_scale(frame)
    labels = []
    left = 1 - between(frame, 655, 668)
    for i, (vector, times) in enumerate(zip(REAL, REAL_COME, strict=True), 1):
        at = camera.page(CUBE * (1.07 * vector - 0.5))
        labels.append((f"a{i}", at, between(frame, *times) * left))
    left = 1 - between(frame, 768, 778)
    for i, (vector, times) in enumerate(
        zip(RECIPROCAL, RECIPROCAL_COME, strict=True), 1
    ):
        at = camera.page(1.17 * size * vector)
        labels.append((f"b{i}", at, between(frame, *times) * left))
    left = between(frame, *POINTS_COME) * (1 - between(frame, 882, 887))
    for name, point in POINTS.items():
        offset = (27, 27) if name == "G" else (28, -26)
        labels.append((name, camera.page(size * np.array(point)) + offset, left))
    return labels


# The three crystals. Lengths are in cell edges.


@dataclass(frozen=True)
class Crystal:
    start: float  # the lattice points come
    fills: tuple[float, float]  # the scene grows to the whole page
    shrinks: tuple[float, float]  # and goes into its panel
    stop: float
    turned: tuple[float, float, float]  # degrees at a frame, and per frame
    sizes: tuple[float, float, float]  # units per edge: block, page, panel
    pivot: tuple[float, float, float]
    lattice: np.ndarray  # rows are vectors; the points are their integer sums
    block: np.ndarray
    grows: tuple[float, float]  # the points become atoms
    slides: tuple[float, float]
    slide: np.ndarray  # from the lattice point to the other atom of the basis
    colours: tuple[tuple[int, int, int], tuple[int, int, int]]
    radii: tuple[tuple[float, float, float], tuple[float, float, float]]
    bonds: np.ndarray
    bare: float = 0.076  # radius of a lattice point before its atoms come
    front: float = 3.6  # how far the slab comes towards the eye, in vectors


CUBES = np.array(list(product((-1, 0), repeat=3)))
F_BLOCK = (CUBES[:, None] + sim.F_POINTS[None]).reshape(-1, 3)
TILT = 30
HCP = np.roll(sim.HEXAGONAL, 1, axis=1)  # its axis lies along the first
QUARTER = np.array([-0.25, -0.25, 0.25])

CRYSTALS = {
    "NaCl": Crystal(
        902, (964, 994), (994, 1009), 1051, (915, 59, -0.6), (2.75, 4.8, 2.38),
        (0, 0, 0), sim.CUBIC_F, F_BLOCK, (922, 941), (930, 952), np.array([0, 0.5, 0]),
        ((168, 85, 247), (31, 191, 31)), ((0.1, 0.084, 0.1), (0.178, 0.145, 0.178)),
        np.empty((0, 3)),
    ),
    "Si": Crystal(
        1054, (1111, 1146), (1143, 1158), 1199, (1075, 193, -0.602), (2.63, 4.44, 2.3),
        (-0.5, -0.5, 0), sim.CUBIC_F, F_BLOCK, (1083, 1094), (1083, 1102), QUARTER,
        ((240, 200, 160), (240, 200, 160)), ((0.094, 0.105, 0.087), (0.094, 0.105, 0.087)),
        QUARTER * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]),
    ),
    "Mg": Crystal(
        1204, (1250, 1280), (1294, 1309), 1360, (1212, 340.8, -0.602), (1.56, 2.69, 1.43),
        (0.727, 0, 0.578), HCP, sim.STEPS @ HCP, (1222, 1243), (1230, 1252), np.array([1 / 3, 2 / 3, 1 / 2]) @ HCP,
        ((112, 204, 24), (188, 235, 120)), ((0.245, 0.24, 0.2), (0.245, 0.24, 0.2)),
        np.empty((0, 3)), 0.12, -0.7,
    ),
}  # fmt: skip


def crystal_at(frame: float) -> Crystal | None:
    for crystal in CRYSTALS.values():
        if crystal.start <= frame < crystal.stop:
            return crystal
    return None


def crystal_angle(crystal: Crystal, frame: float) -> float:
    at, angle, speed = crystal.turned
    return angle + speed * (frame - at)


def eased(crystal: Crystal, frame: float, values: tuple[float, float, float]) -> float:
    """A length of the block that fills the page and then shrinks into the panel."""
    block, whole, panel = values
    out = between(frame, *crystal.fills)
    back = between(frame, *crystal.shrinks)
    return block + out * (whole - block) + back * (panel - whole)


def sites(crystal: Crystal) -> tuple[np.ndarray, np.ndarray]:
    """Lattice points from the pivot, and which are in the first block. The rest
    are a slab across the line of sight, wide enough for the page."""
    reach = range(-9, 10)
    points = np.array(list(product(reach, repeat=3))) @ crystal.lattice
    first = (np.abs(points[:, None] - crystal.block[None]).max(-1) < 1e-6).any(1)
    middle = crystal_angle(crystal, crystal.shrinks[1])
    camera = Camera(np.radians(middle), 1, 0, np.radians(TILT))
    across, up, _ = camera.view(points - crystal.pivot).T
    # The slab's faces are the crystal's planes nearest to the page.
    level = Camera(np.radians(45 * round(middle / 45)), 1, 0, 0)
    depth = level.view(points - crystal.pivot)[:, 2]
    deep = np.abs(crystal.lattice).max()
    wide = 5.4 / crystal.sizes[2]
    slab = (
        (depth > -3.6 * deep)
        & (depth < crystal.front * deep)
        & (np.abs(across) < wide)
        & (np.abs(up) < wide)
    )
    keep = first | slab
    return points[keep] - crystal.pivot, first[keep]


sites_of = lru_cache(maxsize=3)(lambda name: sites(CRYSTALS[name]))


def solid(frame: float, crystal: Crystal) -> np.ndarray:
    name = next(key for key, value in CRYSTALS.items() if value is crystal)
    points, first = sites_of(name)
    shrunk = between(frame, *crystal.shrinks)
    canvas = page(crystal_angle(crystal, frame), TILT, 1, 960 + shrunk * (585 - 960))
    size = eased(crystal, frame, crystal.sizes)
    reach = 2.2 + 1.4 * between(frame, *crystal.fills)  # the slab is deeper
    canvas.reach = reach * size * np.abs(crystal.lattice).max()
    start = crystal.start
    second = between(frame, *crystal.slides)
    coloured = between(frame, start + 19, start + 25)
    atoms = between(frame, *crystal.grows)
    far = np.linalg.norm(canvas.camera.view(points)[:, :2], axis=1)
    fill = crystal.fills[0] + 6 + 9 * far / far.max()
    alone = np.array([
        between(frame, start - 3, start + 7) if inside else between(frame, at, at + 14)
        for inside, at in zip(first, fill, strict=True)
    ])  # fmt: skip
    ends = canvas.camera.view(size * points)
    others = canvas.camera.view(size * (points + second * crystal.slide))
    colour = INK + coloured * (np.array(crystal.colours[0]) - INK)
    radii = [size * eased(crystal, frame, radius) for radius in crystal.radii]
    # The bare lattice has smaller points than the atoms that take their place.
    bare = crystal.bare * size
    radius, partner = (bare + atoms * (full - bare) for full in radii)
    for at, other, grown in zip(ends, others, alone, strict=True):
        canvas.ball(at, grown * radius, colour)
        if coloured:
            canvas.ball(other, grown * partner, np.array(crystal.colours[1]))
    bonded = between(frame, start + 49, start + 58)
    if bonded and len(crystal.bonds):
        bond(canvas, crystal, size, points, alone, bonded)
    return cropped(canvas.strip(), shrunk)


BOND = np.array([176, 165, 149])


def bond(
    canvas: Canvas,
    crystal: Crystal,
    size: float,
    points: np.ndarray,
    alone: np.ndarray,
    bonded: float,
) -> None:
    """Rods that grow from the middle of each bond, once both atoms are there."""
    known = {tuple(np.round(p, 4)): g for p, g in zip(points, alone, strict=True)}
    for point, grown in zip(points, alone, strict=True):
        for way in crystal.bonds:
            owner = tuple(np.round(point + way - crystal.slide, 4))
            both = between(min(grown, known.get(owner, 0)), 0.5, 1) * bonded
            if both:
                middle, half = point + way / 2, way / 2 * both
                stops = canvas.camera.view(
                    size * np.array([middle - half, middle + half])
                )
                canvas.rod(*stops, 0.023 * size, BOND)


def cropped(scene: np.ndarray, shrunk: float) -> np.ndarray:
    """White outside a window that goes from the whole page to the panel."""
    window = np.full_like(scene, 1) * PAPER
    left, top, bottom = (round(shrunk * edge) for edge in (270, 105, 855))
    inside = slice(top, 1920 - bottom), slice(left, 1080 - left)
    window[inside] = scene[inside]
    return window


def crystals(frame: float) -> np.ndarray:
    crystal = crystal_at(frame)
    if crystal is None:
        return np.broadcast_to(PAPER, (1920, 1080, 3)).copy()
    scene = solid(frame, crystal)
    if left := between(frame, crystal.stop - 10, crystal.stop - 1):
        scene += left * (PAPER - scene)
    return scene


def picture(second: float) -> np.ndarray:
    frame = second * 30
    if frame < CUTS[0]:
        return lattice(frame)
    if frame < CHOSEN_MOVES[0]:
        return table(frame)
    if frame < ZONE_GOES[1]:
        return reciprocal_space(frame)
    return crystals(frame)


def labels(second: float) -> list[tuple[str, np.ndarray, float]]:
    """Name of each label, where its middle goes, and how grown it is."""
    frame = second * 30
    if frame < CUTS[0]:
        return lattice_labels(frame)
    if CHOSEN_MOVES[1] < frame < ZONE_GOES[1]:
        return reciprocal_labels(frame)
    return []

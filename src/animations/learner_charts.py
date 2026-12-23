"""The maps, scatter charts and molecule of the reel on what a network learns."""

import itertools
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from animations import alanine, alanine_data
from animations import learner_data as data
from animations.canvas import PAPER, Camera, Canvas
from animations.marks import smooth

SIDE = 1800  # pixels of a map, along each angle
DOT_SIDE = 1838
BLACK, RED, GREEN = (17, 17, 17), (176, 58, 46), (31, 122, 80)
NAVY, CELL = (45, 90, 160), (192, 208, 234)
HEAT = (
    (0, 0.12, 0.35, 0.6, 1),
    ((253, 253, 253), (250, 232, 226), (232, 160, 145), (192, 60, 43), (95, 15, 12)),
)
DOUBT = (
    (0, 0.3, 0.6, 1),
    ((248, 250, 254), (200, 215, 238), (80, 120, 185), (20, 60, 135)),
)
SHORT, WHOLE = 47.0, 102.0  # kJ/mol, the reach of the two scatter charts

# The view of the molecule: turned about the bond that points up, then tipped.
YAW, PITCH, NEARER = np.radians(26), np.radians(8), 0.02
REACH = 5.4  # Å, half the box that holds the molecule
CARBON, OCHRE = (62, 64, 69), (243, 160, 10)
PAINTS = {"C": CARBON, "N": (58, 98, 176), "O": (188, 50, 36), "H": (214, 214, 214)}
BALL, SMALL_BALL, ROD = 0.33, 0.235, 0.115  # Å


def tinted(share: np.ndarray, ramp) -> np.ndarray:
    stops, colours = ramp
    parts = [np.interp(share, stops, part) for part in np.transpose(colours)]
    return np.stack(parts, -1)


def upright(values: np.ndarray) -> np.ndarray:
    """An array over (φ, ψ) as a picture with φ to the right and ψ up."""
    return np.swapaxes(values, 0, 1)[::-1]


def picture(values: np.ndarray) -> Image.Image:
    return Image.fromarray(np.rint(upright(values)).clip(0, 255).astype(np.uint8))


def cells(values: np.ndarray) -> np.ndarray:
    """A value per cell, repeated over the pixels of the cell."""
    at = (np.arange(SIDE) + 0.5) * data.POINTS / SIDE
    near = np.rint(at).astype(int) % data.POINTS
    return values[near][:, near]


def fine(values: np.ndarray, count: int = 360) -> np.ndarray:
    side = (np.arange(count) + 0.5) * 360 / count - 180
    at = np.stack(np.meshgrid(side, side, indexing="ij"), -1)
    return alanine_data.energy(at, alanine_data.coefficients(values.astype(float)))


def border(kept: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The line around the cells in `kept`, in steps of the map."""
    lines = []
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    for i in range(data.POINTS):
        for j in range(data.POINTS):
            held = [
                kept[(i + a) % data.POINTS, (j + b) % data.POINTS] for a, b in corners
            ]
            crossed = [
                np.add(corners[k], corners[(k + 1) % 4]) / 2 + (i, j)
                for k in range(4)
                if held[k] != held[(k + 1) % 4]
            ]
            lines += list(zip(crossed[::2], crossed[1::2], strict=True))
    return lines


def gridded(image: Image.Image) -> Image.Image:
    pen = ImageDraw.Draw(image, "RGBA")
    for k in (1, 2, 3):
        at = k * SIDE / 4
        pen.line([at, 0, at, SIDE], fill=(0, 0, 0, 14), width=3)
        pen.line([0, at, SIDE, at], fill=(0, 0, 0, 14), width=3)
    return image


def bordered(image: Image.Image, colour: tuple) -> Image.Image:
    """The picture with a grid and the border of what the molecule saw."""
    image = image.resize((SIDE, SIDE), Image.Resampling.BICUBIC)
    image = gridded(image)
    pen = ImageDraw.Draw(image)
    step = SIDE / data.POINTS
    for start, stop in border(data.seen()):
        ends = [start[0] * step, SIDE - start[1] * step]
        ends += [stop[0] * step, SIDE - stop[1] * step]
        pen.line(ends, fill=colour, width=6)
    return image


@lru_cache(maxsize=8)
def error_map(after: bool = False, inside: bool | None = None) -> Image.Image:
    """Where the network is wrong. `inside` keeps only one side of the border."""
    off = np.abs(data.exam(after) - data.truth())
    top = np.abs(data.exam() - data.truth()).max()
    share = np.clip(fine(off) / top, 0, 1)
    if inside is not None:
        near = np.rint((np.arange(360) + 0.5) / 5).astype(int) % data.POINTS
        share = share * (data.seen()[near][:, near] == inside)
    return bordered(picture(tinted(share, HEAT)), NAVY)


@lru_cache(maxsize=1)
def asked_map() -> Image.Image:
    """The error map with the 200 shapes the five networks disagree on most."""
    image = error_map().copy()
    pen = ImageDraw.Draw(image)
    step = SIDE / data.POINTS
    for place in data.answers()["asked"]:
        row, column = divmod(int(place), data.POINTS)
        x, y = row * step, SIDE - column * step
        pen.ellipse(
            [x - 9, y - 9, x + 9, y + 9], fill=GREEN, outline="#123B2A", width=2
        )
    return image


@lru_cache(maxsize=1)
def doubt_map() -> Image.Image:
    apart = data.spread()
    share = np.clip(fine(apart) / apart.max(), 0, 1)
    return bordered(picture(tinted(share, DOUBT)), BLACK)


@lru_cache(maxsize=1)
def empty_map() -> Image.Image:
    return bordered(Image.new("RGB", (SIDE, SIDE), "#FDFDFD"), BLACK)


@lru_cache(maxsize=1)
def height_map() -> Image.Image:
    share = np.clip(fine(data.truth()) / 80, 0, 1)[..., None]
    return picture(253 - (253 - 62) * np.repeat(share, 3, -1))


@lru_cache(maxsize=1)
def visits() -> tuple[np.ndarray, np.ndarray]:
    """When the molecule first entered each cell, and the pixel of every shape."""
    turns = data.turns()
    place = np.rint((turns + 180) / alanine_data.STEP).astype(int) % data.POINTS
    first = np.full((data.POINTS, data.POINTS), len(turns))
    np.minimum.at(first, tuple(place.T), np.arange(len(turns)))
    return first, ((turns + 180) / 360 * 900).astype(int) % 900


@lru_cache(maxsize=2)
def walked_map(entered: int, dotted: int) -> Image.Image:
    """The cells of the first `entered` shapes and the dots of the first `dotted`."""
    first, spots = visits()
    page = np.where(cells(first < entered)[..., None], CELL, PAPER)
    count = np.zeros((900, 900))
    np.add.at(count, tuple(spots[:dotted].T), 1)
    ink = 1 - 0.93**count
    ink = np.repeat(np.repeat(ink, 2, 0), 2, 1)[..., None]
    return gridded(picture(page + ink * (np.array(BLACK) - page)))


def dotted(groups, radius: float, diagonal: bool) -> Image.Image:
    """Points of the unit square: groups of (points, colour, opacity)."""
    page = Image.new("RGB", (DOT_SIDE, DOT_SIDE), "#FDFDFD")
    if diagonal:
        ImageDraw.Draw(page).line([0, DOT_SIDE, DOT_SIDE, 0], fill="#8E8E8E", width=3)
    for points, colour, opacity in groups:
        mask = Image.new("L", page.size)
        pen = ImageDraw.Draw(mask)
        inside = points[(points >= 0).all(1) & (points <= 1).all(1)]
        for x, y in inside * (1, -1) * DOT_SIDE + (0, DOT_SIDE):
            pen.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=round(255 * opacity),
            )
        page.paste(colour, (0, 0), mask)
    return page


@lru_cache(maxsize=1)
def grade_chart() -> Image.Image:
    """What the network answers against the truth, on shapes held back."""
    held = data.answers()
    points = np.column_stack([held["held_truth"], held["held_answers"][data.ONE]])
    return dotted([(points[::16] / SHORT, BLACK, 0.8)], 3.6, True)


@lru_cache(maxsize=2)
def exam_chart(reach: float, unseen: float) -> Image.Image:
    """The same chart over the whole map, up to `reach` kJ/mol."""
    points = np.stack([data.truth(), data.exam()], -1) / reach
    kept = data.seen()
    groups = [(points[~kept], RED, 0.6 * unseen), (points[kept], BLACK, 0.8)]
    return dotted(groups, 3.6, True)


@lru_cache(maxsize=1)
def doubt_points() -> tuple[np.ndarray, np.ndarray]:
    """Every cell as (disagreement, error) in the unit square, and the mean line."""
    apart, off = data.spread(), np.abs(data.exam() - data.truth())
    wide, tall = 1.04 * apart.max(), 1.04 * off.max()
    points = np.stack([apart / wide, off / tall], -1)
    edges = np.linspace(0, 1, 14)
    middle = []
    for low, high in itertools.pairwise(edges):
        within = (points[..., 0] >= low) & (points[..., 0] < high)
        if within.sum() > 4:
            middle.append(((low + high) / 2, points[..., 1][within].mean()))
    return points, np.array(middle)


@lru_cache(maxsize=1)
def doubt_chart() -> Image.Image:
    points, _ = doubt_points()
    kept = data.seen()
    groups = [(points[~kept], RED, 0.6), (points[kept], BLACK, 0.8)]
    return dotted(groups, 3.6, False)


def lay(page: np.ndarray, image: Image.Image, box, opacity: float = 1) -> None:
    """Scale a picture into a box of page pixels, of any size and place."""
    x0, y0, x1, y1 = box
    left, top = max(round(x0), 0), max(round(y0), 0)
    right, bottom = min(round(x1), page.shape[1]), min(round(y1), page.shape[0])
    if opacity <= 0 or right - left < 1 or bottom - top < 1:
        return
    wide, tall = image.width / (x1 - x0), image.height / (y1 - y0)
    part = (
        max((left - x0) * wide, 0),
        max((top - y0) * tall, 0),
        min((right - x0) * wide, image.width),
        min((bottom - y0) * tall, image.height),
    )
    size = (right - left, bottom - top)
    seen = image.resize(size, Image.Resampling.BICUBIC, box=part)
    ink = np.asarray(seen.convert("RGBA"), np.float32)
    view = page[top:bottom, left:right]
    view += opacity * ink[..., 3:] / 255 * (ink[..., :3] - view)


def turned(at: tuple[float, float]) -> np.ndarray:
    """The atoms for angles (φ, ψ) as the reel looks at them, in Å from Cα."""
    _, _, names = alanine.poses()
    sites = alanine.pose(alanine.Now(*at))
    index = {name: k for k, name in enumerate(names)}
    sites = sites - sites[index["ALA.CA"]]
    up = sites[index["ALA.CB"]] / np.linalg.norm(sites[index["ALA.CB"]])
    right = sites[index["ALA.C"]] - sites[index["ALA.N"]]
    right = right - (right @ up) * up
    right /= np.linalg.norm(right)
    x, y, z = (sites @ np.column_stack([right, up, np.cross(right, up)])).T
    x, z = x * np.cos(YAW) + z * np.sin(YAW), z * np.cos(YAW) - x * np.sin(YAW)
    y, z = y * np.cos(PITCH) - z * np.sin(PITCH), z * np.cos(PITCH) + y * np.sin(PITCH)
    return np.column_stack([x, y, z])


def molecule(page, at, place, scale: float, lit: tuple = (), opacity: float = 1):
    """Draw it with Cα at `place`. The bond between the atoms `lit` is ochre."""
    x, y = place
    top, bottom = (int(np.clip(y + k * REACH * scale, 0, 1920)) for k in (-1, 1))
    left, right = (int(np.clip(x + k * REACH * scale, 0, 1080)) for k in (-1, 1))
    if opacity <= 0 or bottom - top < 2 or right - left < 2:
        return
    _, bonds, names = alanine.poses()
    spots = turned(at)
    wide = 1 / (1 - NEARER * spots[:, 2])
    spots[:, :2] *= wide[:, None]
    spots[:, 0] += (x - 540) / scale
    spots[:, 2] += 20  # Depths this far in front stay out of the fog.
    canvas = Canvas(Camera(0, scale, y, 0), 1, top, bottom - top)
    canvas.outline = 0
    paints = [
        np.array(OCHRE if name in lit else PAINTS[name.split(".")[1][0]], float)
        for name in names
    ]
    for a, b in bonds:
        middle = (spots[a] + spots[b]) / 2
        for k in (a, b):
            canvas.rod(spots[k], middle, ROD * wide[k], paints[k])
    for k, name in enumerate(names):
        radius = SMALL_BALL if name.split(".")[1][0] == "H" else BALL
        canvas.ball(spots[k], radius * wide[k], paints[k])
    view = page[top:bottom, left:right]
    view += opacity * (canvas.strip()[:, left:right] - view)


def between(start, stop, share: float) -> tuple[float, float]:
    """Angles on the short way from one shape to another."""
    way = (np.subtract(stop, start) + 180) % 360 - 180
    at = np.asarray(start) + smooth(share) * way
    return tuple((at + 180) % 360 - 180)

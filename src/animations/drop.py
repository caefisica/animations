"""Render the contact angle reel: `python -m animations.drop [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial

import numpy as np
from PIL import Image

from animations import film
from animations.drop_data import (
    ACROSS,
    CONTACT,
    SPREAD,
    UP,
    WALL,
    run,
    shape,
    trend,
)
from animations.drop_sim import COUNT, GAP, KEEP, KELVIN, LAYERS, WELL, graphite
from animations.film import INK, decimal
from animations.lab_page import (
    CHART,
    NAVY,
    RUST,
    SMALL,
    Sheet,
    arrow,
    caption,
    card,
    compose,
    grey,
    mono,
    rust,
    shaded,
    table,
    titled,
)
from animations.marks import area, circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

SECONDS = 30
LAST = SECONDS * FPS - 1

# Scenes end at these frames.
SKETCH, FILM, END = 210, 538, LAST + 100
CARD = (212, 268)
START, HURRY = 270, 431  # the clock starts, and then runs faster
SCENES = {s: 538 + 60 * i for i, s in enumerate((0.5, 0.75, 1.0, 1.25, 1.5, 2.0))}


# The sketch: a drop on a wall and the three tensions where they meet.

FLOOR = 828
MIDDLE = 541
DROP = 42_200  # px², the same for every angle
FIRST = np.radians(95)
SWEEP = 126


def slant(frame: int) -> float:
    """Contact angle of the sketch, in radians."""
    first, wide, narrow = np.cos(FIRST), np.cos(np.radians(143)), np.cos(np.radians(25))
    cosine = first + (wide - first) * smooth((frame - 129) / 19)
    cosine += (narrow - wide) * smooth((frame - 145) / 49)
    return float(np.arccos(cosine))


def outline(angle: float) -> tuple[np.ndarray, float]:
    """The arc of the drop, and half of its base."""
    radius = np.sqrt(DROP / (angle - np.sin(angle) * np.cos(angle)))
    turns = np.linspace(-angle, angle, 90)
    x = MIDDLE + radius * np.sin(turns)
    y = FLOOR - radius * (np.cos(turns) - np.cos(angle))
    return np.column_stack([x, y]), radius * np.sin(angle)


def ground() -> str:
    marks = [rule(140, FLOOR, 940, FLOOR, INK, 3)]
    for x in np.arange(143, 925, 30.6):
        marks.append(rule(x - 4, FLOOR + 29, x + 24, FLOOR + 1, "#7F868E", 1.6))
    return "".join(marks)


def sessile(frame: int) -> str:
    angle = slant(frame)
    arc, half = outline(angle)
    marks = [area(arc, "#D8E0EC"), curve(arc, INK, 3)]
    corner = np.array([MIDDLE + half, FLOOR])
    if frame < SWEEP:
        marks.append(tensions(frame, corner, angle))
    if seen := smooth((frame - 84) / 12):
        turns = np.pi - np.linspace(0, angle, 40)
        ring = np.column_stack([np.cos(turns), -np.sin(turns)])
        color = faded(RUST, seen)
        marks.append(curve(corner + 63 * ring, color, 3))
        x, y = corner + 100 * ring[20]
        marks.append(level(y + 12, 36, color, "$bold(theta)$", x=x))
    return "".join(marks)


def tensions(frame: int, corner: np.ndarray, angle: float) -> str:
    pulls = (
        ("L V", 32, (-np.cos(angle), -np.sin(angle)), 148, RUST, (758, 656)),
        ("S V", 48, (1, 0), 152, NAVY, (886, 807)),
        ("S L", 66, (-1, 0), 142, "#111418", (536, 899)),
    )
    marks = []
    for name, start, way, long, color, (x, y) in pulls:
        if grown := smooth((frame - start) / 16):
            tip = corner + grown * long * np.array(way)
            marks.append(arrow(corner, tip, color, 4.2, 16))
            shown = faded(color, grown)
            marks.append(level(y, 37, shown, f"$bold(gamma_({name}))$", x=x))
    return "".join(marks)


def cosine_axes(xs, title: str, one: float, unit: float) -> str:
    ys = [(one + unit * (1 - v), f"*{str(v).replace('-', '−')}*") for v in (-1, 0, 1)]
    zero = rule(CHART.left, one + unit, CHART.right, one + unit, "#C3CBD7", 1.4)
    name = "$bold(cos theta)$"
    size = 38 if xs else 36
    return (
        shaded(CHART)
        + zero
        + film.axes(xs, ys, title, name, (60, 1428), CHART, 30, 30, size)
    )


def idea_axes() -> str:
    marks = cosine_axes([], "", 1289, 139)
    return marks + level(1622, 36, INK, "*atracción de la pared*")


def idea_at(cosine: float) -> tuple[float, float]:
    return 157 + 354 * (cosine + 1), 1428 - 139 * cosine


def idea(frame: int) -> str:
    share = np.clip((frame - 13.3) / 27.2, 0, 1)
    if not share:
        return ""
    path = np.array([idea_at(-1), idea_at(1), (CHART.right, 1289)])
    until = CHART.left + share * (CHART.right - CHART.left)
    line = np.array(
        [p for p in path if p[0] < until] + [(until, np.interp(until, *path.T))]
    )
    marks = curve(line, INK, 2.6, "(11pt, 7pt)")
    if seen := smooth((frame - SWEEP) / 6):
        spot = idea_at(np.cos(slant(frame)))
        marks += circle(spot, 9, f'fill: rgb("{faded(RUST, seen)}")')
    return marks


def leaning(frame: int) -> str:
    return caption(f"$bold(theta)$ = {np.degrees(slant(frame)):.0f}°")


# The simulation: the drop on a sheet of graphite, seen from above.

SCALE = 79  # px per nm
VIEW = (127, 232, 951, 951)  # left, top, right, bottom of the picture on the page
CENTRE = (532, 747)
AZIMUTH, HEIGHT = np.radians(19.7), np.radians(24.3)


def seen_from(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where points in nm fall on the picture, and how near they are."""
    x = points[..., 0] * np.cos(AZIMUTH) - points[..., 1] * np.sin(AZIMUTH)
    near = points[..., 0] * np.sin(AZIMUTH) + points[..., 1] * np.cos(AZIMUTH)
    down = near * np.sin(HEIGHT) - points[..., 2] * np.cos(HEIGHT)
    flat = np.stack([x, down], -1) * SCALE + np.array(CENTRE) - VIEW[:2]
    return flat, near * np.cos(HEIGHT) + points[..., 2] * np.sin(HEIGHT)


@lru_cache(maxsize=1)
def sheet_of_carbon() -> Image.Image:
    """The top sheet of the graphite, with its bonds."""
    carbons, box = graphite()
    top = carbons[carbons[:, 2] > -GAP / 2] - [box[0] / 2, box[1] / 2, 0]
    gaps = np.linalg.norm(top[:, None, :2] - top[None, :, :2], axis=-1)
    flat, _ = seen_from(top)
    paper = Sheet(VIEW)
    for a, b in np.argwhere(np.triu(gaps < 0.16, 1)):
        paper.stroke(flat[a], flat[b], 2.7, Sheet.LINE)
    return paper.image


@lru_cache(maxsize=2)
def drop_picture(strength: float, index: int) -> np.ndarray:
    bodies = run(strength)[0][index]
    flat, near = seen_from(bodies)
    paper = Sheet(VIEW)
    paper.image.paste(sheet_of_carbon())
    touching = bodies[:, 0, 2] < CONTACT
    for i in np.argsort(near[:, 0]):
        paper.molecule(flat[i], touching[i])
    return paper.picture()


def elapsed(frame: int) -> float:
    """Time of the simulation in ns."""
    slow = 0.0186 * (np.clip(frame, START, HURRY) - START)
    return float(min(slow + 0.0648 * max(frame - HURRY, 0), 10))


def strength_of(frame: int) -> float:
    return [s for s, start in SCENES.items() if frame >= start or s == 0.5][-1]


def scene(frame: int) -> tuple[np.ndarray, float] | None:
    """The picture of the simulation, and how strongly it shows."""
    if frame < CARD[0]:
        return None
    if frame < FILM:
        seen = 0.25 * smooth((frame - CARD[0]) / 11) + 0.75 * smooth((frame - 257) / 12)
        return drop_picture(1.0, round(1000 * elapsed(frame) / KEEP)), seen
    strength = strength_of(frame)
    share = min((frame - SCENES[strength]) / 58, 1)
    last = len(run(strength)[0]) - 1
    return drop_picture(strength, round(share * last)), 1


def clock(frame: int) -> str:
    if frame < FILM:
        text = f"t = {comma(elapsed(frame), 2):>6} ns"
    else:
        text = f"λ = {comma(strength_of(frame), 2)}"
    return mono(212, 37.3, INK, text, 1008, "right")


# The density map and its circle.

WIDE = 4.46


def map_at(far, high) -> np.ndarray:
    x = (SMALL.left + SMALL.right) / 2 + np.asarray(far) * 53.9
    return np.stack([x, SMALL.base - 73 * np.asarray(high)], -1)


def map_axes() -> str:
    xs = [
        (float(map_at(v, 0)[0]), f"*{comma(v, 1) if v % 1 else int(v)}*")
        for v in (-2.5, 0, 2.5)
    ]
    ys = [(float(map_at(0, v)[1]), f"*{v}*") for v in (0, 2, 4)]
    return film.axes(
        xs, ys, "$bold(r)$ (nm)", "$bold(z)$ (nm)", (88, 1428), SMALL, 30, 30, 38
    )


@lru_cache(maxsize=1)
def density_map() -> np.ndarray:
    """ρ(r, z) as grey values that fill the small chart."""
    density = shape(1.0).density
    far = (
        np.abs(np.arange(SMALL.left, SMALL.right) - (SMALL.left + SMALL.right) / 2)
        / 53.9
    )
    high = (SMALL.base - 0.5 - np.arange(SMALL.top, SMALL.base)) / 73
    columns = np.array(
        [np.interp(high, (UP[1:] + UP[:-1]) / 2, row) for row in density]
    )
    middles = (ACROSS[1:] + ACROSS[:-1]) / 2
    smoothed = np.array([np.interp(far, middles, column) for column in columns.T])
    grey_of = 253 * (1 - np.clip(smoothed / 1400, 0, 1))
    return np.repeat(grey_of[..., None], 3, -1)


def map_marks(frame: int) -> str:
    found = shape(1.0)
    marks = []
    if seen := smooth((frame - 412) / 14):
        for far, high in found.edge:
            for side in (-1, 1):
                spot = map_at(side * far, high)
                marks.append(
                    circle(spot, 2.6, f'fill: rgb("{faded("#C4542E", seen)}")')
                )
    if seen := smooth((frame - 466) / 10):
        half = np.arccos((WALL - found.middle) / found.radius)
        turns = np.linspace(-half, half, 90)
        ring = map_at(
            found.radius * np.sin(turns), found.middle + found.radius * np.cos(turns)
        )
        marks.append(curve(ring, faded("#C4542E", seen), 2.6))
    if seen := smooth((frame - 456) / 10):
        y = float(map_at(0, WALL)[1])
        marks.append(film.dashed((SMALL.left, y), (SMALL.right, y), faded(INK, seen)))
    return "".join(marks)


TABLE = (
    ("Gota", f"{COUNT} aguas"), ("Agua", "SPC/E"), ("Pared", f"grafito, {LAYERS} láminas"), ("", "11 808 C fijos"),
    ("C-O", "Werder 2003"), ("LJ", "corte 1,2 nm"), ("Temp.", f"{KELVIN} K"), ("Paso", "4 fs"), ("Simulado", "10 ns por λ"),
)  # fmt: skip


# The last chart: the cosine against the strength of the wall.


def strength_at(strength, cosine) -> np.ndarray:
    x = 223 + 432.7 * (np.asarray(strength, float) - 0.5)
    return np.stack([x, 1434 - 139 * np.asarray(cosine)], -1)


def strength_axes() -> str:
    ticks = (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2)
    xs = [(float(strength_at(v, 0)[0]), f"*{plain(v)}*") for v in ticks]
    return cosine_axes(xs, "$bold(lambda)$", 1295, 139)


def plain(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def cosine_of(strength: float) -> float:
    if strength >= SPREAD:
        return 1.0
    return float(np.cos(np.radians(shape(strength).angle())))


def strength_points(frame: int) -> str:
    marks = []
    slope, start = trend()
    full = (1 - start) / slope
    if seen := smooth((frame - 846) / 16):
        ends = [(0.347, start + 0.347 * slope), (full, 1), (2.148, 1)]
        line = np.array([strength_at(*end) for end in ends])
        marks.append(curve(line, faded(INK, seen), 2.4, "(11pt, 7pt)"))
    if seen := smooth((frame - 864) / 12):
        x, y = strength_at(full, 1)
        ends = np.array([(x, y), (x, CHART.base)])
        marks.append(curve(ends, faded("#6B7077", seen), 2, "(3pt, 4pt)"))
        marks.append(
            level(1564, 24, faded(INK, seen), "*mojado total*", x=x - 18, align="right")
        )
    now = strength_of(frame)
    for strength, begins in SCENES.items():
        new = smooth((frame - begins - 4) / 6)
        if not new:
            continue
        size = 9 if strength == now else 6.5
        spot = strength_at(strength, cosine_of(strength))
        color = faded(RUST, new)
        if strength < SPREAD:
            style = f'fill: rgb("{color}")'
            if strength == now:
                style += f', stroke: 2pt + rgb("{faded(INK, new)}")'
        else:
            style = f'stroke: 2.4pt + rgb("{color}")'
            marks.append(level(1278, 25, color, "*película*", x=float(spot[0])))
        marks.append(circle(spot, size, style))
    return "".join(marks)


def told(strength: float) -> str:
    end = (
        "película"
        if strength >= SPREAD
        else f"$bold(theta)$ = {shape(strength).angle():.0f}°"
    )
    return caption(f'$bold(epsilon_"CO")$ × {comma(strength, 2)} · {end}')


def head() -> str:
    angle = f"{shape(1.0).angle():.0f}"
    return titled(f"Ángulo de contacto: $theta = {angle}°$ sobre grafito", 48.6)


def angle_told() -> str:
    angle = f"{shape(1.0).angle():.0f}"
    return rust(47, f"cos theta = (z_w - z_c)/R, #h(0.9em) theta = {angle}°")


def doubt() -> str:
    found = shape(1.0)
    low, high = sorted(found.angle(WALL + shift) for shift in (-0.1, 0.1))
    radius = decimal(found.radius, 2)
    return grey(
        f'$R = {radius}$ nm; con $z_w plus.minus 0","1$ nm: {low:.0f}° a {high:.0f}°'
    )


def law() -> str:
    slope, start = trend()
    full = decimal((1 - start) / slope, 2)
    return rust(
        45,
        f"cos theta approx {decimal(start, 2)} + {decimal(slope, 2)} thin lambda "
        f'#h(0.7em) => #h(0.3em) cos theta = 1 "en" lambda approx {full}',
    )


def outcome() -> str:
    first, last = (f"{shape(s).angle():.0f}°" for s in (0.5, 1.25))
    return grey(
        f'$theta$: {first} $->$ {last}; con $lambda >= 1","5$ la gota se extiende: mojado total'
    )


# (start, stop, frames to come, marks)
CUES = (
    (2, END, 12, head),
    (4, SKETCH, 13, ground),
    (2, 31, 11, lambda: caption("una gota sobre una pared")),
    (32, SWEEP, 5, lambda: caption("tres tensiones en la línea de contacto")),
    (8, 118, 9, lambda: rust(50, 'cos theta = (gamma_(S V) - gamma_(S L))/gamma_(L V)')),
    (8, 118, 9, lambda: grey("Young (1805): el equilibrio en la línea de contacto")),
    (126, SKETCH, 9, lambda: rust(46, 'V_"CO" (r) = 4 epsilon_"CO" [(sigma\\/r)^12 - (sigma\\/r)^6]')),
    (126, SKETCH, 9, lambda: grey("más atracción de la pared $=>$ menor $theta$")),
    (2, SKETCH, 14, idea_axes),
    (*CARD, 11, lambda: card(f"gota de {COUNT} aguas SPC/E sobre grafito · {KELVIN} K")),
    (269, FILM, 5, lambda: caption('$bold(epsilon_"CO")$ × 1,00 · en color: la capa de contacto')),
    (277, 414, 10, lambda: rust(47, 'rho(r, z) "alrededor del eje de la gota"')),
    (277, 414, 10, lambda: grey("isodensidad $rho_ell\\/2$ y un círculo con centro en el eje")),
    (270, FILM - 4, 10, lambda: shaded(SMALL)),
    (425, FILM - 4, 10, angle_told),
    (425, FILM - 4, 10, doubt),
    (270, FILM - 4, 10, lambda: table(TABLE)),
    *((start, SCENES.get(s + 0.25, END) if s < 1.5 else (SCENES[2.0] if s == 1.5 else END), 2, partial(told, s)) for s, start in SCENES.items()),
    (543, 714, 9, lambda: rust(46, f'epsilon_"CO" -> lambda thin epsilon_"CO", #h(0.8em) epsilon_"CO" = {decimal(WELL[1], 3)} "kJ/mol"')),
    (543, 714, 9, lambda: grey("$lambda = 0\",\"50 -> 2\",\"00$")),
    (728, END, 9, law),
    (728, END, 9, outcome),
    (541, END, 12, strength_axes),
)  # fmt: skip

MOVING = (
    (5, SKETCH, sessile),
    (13, SKETCH, idea),
    (SWEEP, SKETCH, leaning),
    (START, FILM, clock),
    (270, FILM - 4, lambda frame: map_axes()),
    (412, FILM - 4, map_marks),
    (SCENES[0.5], END, clock),
    (546, END, strength_points),
)


def paint(frame: int) -> np.ndarray:
    seen = smooth(min((frame - 352) / 20, (FILM - 4 - frame) / 8))
    chart = (density_map(), seen) if seen else None
    where = (SMALL.left, SMALL.top, SMALL.right, SMALL.base)
    return compose(frame, LAST, scene(frame), VIEW, CUES, MOVING, chart, where)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("drop", reel, __doc__, SECONDS)

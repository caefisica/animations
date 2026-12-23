"""Render the dissolving salt reel: `python -m animations.salt [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial

import numpy as np

from animations import film, salt_data
from animations.canvas import Camera, Canvas
from animations.film import INK, NOTE, decimal
from animations.lab_page import (
    CHART,
    RUST,
    SMALL,
    SOFT,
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
from animations.marks import area, curve, faded, rule, smooth
from animations.palette import comma
from animations.salt_data import KINDS, SODIUM, kinds, run
from animations.salt_sim import COUNT, SIDE, SPACING, crystal
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 900
CARD, FILM, SITES = 215, 268, 540  # frames where the scenes start
PAPER = np.array([242, 224, 198], float)
GROUND, BORDER = "#E6D2A8", "#CDB48C"
DYES = {
    INK: "#3A2414",
    SOFT: "#5C4026",
    NOTE: "#7A5236",
    "#8A8A8A": "#8B6B4A",
    "#D4D6DE": BORDER,
}
COLORS = ("#D98E04", "#B0461F", "#1F4E9E", "#5B2A86")
VIEW = (128, 263, 952, 951)  # left, top, right, bottom of the picture on the page
CENTRE = 607


def dyed(marks: str) -> str:
    """The same marks in the browns of this page."""
    for color, brown in DYES.items():
        marks = marks.replace(color, brown)
    return marks


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], float)


# The crystal as outlined circles, each kind of site colored in turn.

STEPS = ((38, 48), (78, 94), (118, 140), (150, 178))  # frames
CIRCLE = {True: 14.5, False: 26.0}  # px, sodium and chloride


def flat_crystal(frame: int) -> np.ndarray:
    camera = Camera(-np.radians(125 - 0.1187 * frame), 244, CENTRE - VIEW[1], ELEVATION)
    right, up, near = camera.view(crystal()[0]).T
    picture = np.broadcast_to(PAPER, (VIEW[3] - VIEW[1], VIEW[2] - VIEW[0], 3)).copy()
    inner = smooth((frame - STEPS[3][0]) / 14)
    for i in np.argsort(near):
        kind = kinds()[i]
        new = smooth((frame - STEPS[kind][0]) / 10)
        fill = PAPER + new * (rgb(COLORS[kind]) - PAPER)
        stamp_circle(
            picture,
            (540 - VIEW[0] + 244 * right[i], camera.centre - 244 * up[i]),
            CIRCLE[bool(SODIUM[i])],
            fill,
            1 if kind == 3 else 1 - 0.75 * inner,
        )
    return picture


def stamp_circle(picture, at, radius: float, fill: np.ndarray, opacity: float) -> None:
    (x, y), reach = at, int(radius) + 3
    left, top = int(x) - reach, int(y) - reach
    box = picture[top : top + 2 * reach + 1, left : left + 2 * reach + 1]
    rows, columns = np.mgrid[: box.shape[0], : box.shape[1]] + 0.5
    away = np.hypot(columns + left - x, rows + top - y)[..., None]
    inside = np.clip(radius - away + 0.5, 0, 1)
    ring = np.clip(radius + 1 - away, 0, 1) * np.clip(away - radius + 1.5, 0, 1)
    box += opacity * inside * (fill - box)
    box += opacity * ring * (rgb(DYES[INK]) - box)


# The simulation, with shaded balls.

ELEVATION = np.radians(23)
RADIUS = {True: 0.085, False: 0.162}  # nm
SODIUM_COLOR, CHLORIDE_COLOR, LOOSE = "#6A2FA0", "#0A6852", "#C8552B"
OXYGEN, HYDROGEN, CAPTURED = "#D3A797", "#F0DCCB", "#B52A22"
SHOWN = 0.33  # nm, water this near an ion is drawn
STICK, EDGE = 0.008, 0.026
BOXED = 568  # frame where the edges of the box come


class Solid(Canvas):
    """Balls and rods on cream paper, all equally clear."""

    def __init__(self, camera: Camera) -> None:
        super().__init__(camera, np.inf, VIEW[1], VIEW[3] - VIEW[1])
        self.colour[:] = PAPER

    def fade(self, depth: np.ndarray) -> np.ndarray:
        return np.zeros_like(depth)


def time_of(frame: int) -> float:
    """Time in ps of a frame of the simulation."""
    if frame >= SITES:
        return float(np.clip(300 + 60.5 * (frame - SITES - 5), 0, 1000 * LENGTH))
    left = float(salt_data.exits().min())
    knots = np.array([(268, 0), (296, 41), (333, 99), (370, 143), (425, 187)], float)
    knots[:, 1] *= left / 187
    late = [(481, left + 45), (500, left + 65), (518, 359), (540, 480)]
    return float(np.interp(frame, *np.concatenate([knots, late]).T))


def camera_at(frame: int) -> Camera:
    if frame < SITES:
        # From this side the first ion leaves along the page, not toward the eye.
        angle = 110.5 - 0.05 * (frame - 280)
        return Camera(-np.radians(angle), 201, CENTRE, ELEVATION)
    scale = 201 - 131.5 * smooth((frame - 540) / 62)
    return Camera(-np.radians(59.2 + 0.1545 * (frame - 600)), scale, CENTRE, ELEVATION)


def ion_colors(frame: int) -> np.ndarray:
    if frame >= SITES:
        return np.array([rgb(color) for color in COLORS])[kinds()]
    colors = np.where(SODIUM[:, None], rgb(SODIUM_COLOR), rgb(CHLORIDE_COLOR))
    colors[salt_data.first()] = rgb(LOOSE)
    return colors


def solid(frame: int, boxed: bool) -> np.ndarray:
    camera = camera_at(frame)
    now = run().frame(time_of(max(frame, FILM)))
    ions, water = run().around(now)
    canvas = Solid(camera)
    for place, sodium, color in zip(
        camera.view(ions), SODIUM, ion_colors(frame), strict=True
    ):
        canvas.ball(place, RADIUS[bool(sodium)], color)
    gaps = np.linalg.norm(water[:, None, 0] - ions[None], axis=-1)
    caught = gaps[:, salt_data.first()] < salt_data.NEAR
    for i in np.flatnonzero(gaps.min(1) < SHOWN):
        oxygen, *hydrogens = camera.view(water[i])
        red = frame < SITES and caught[i]
        for hydrogen in hydrogens:
            canvas.rod(oxygen, hydrogen, STICK, rgb(DYES[INK]))
            canvas.ball(hydrogen, 0.018, rgb(HYDROGEN))
        canvas.ball(oxygen, 0.036, rgb(CAPTURED if red else OXYGEN))
    if boxed:
        half = run().boxes[now] / 2
        corners = half * np.array(
            [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        )
        seen = camera.view(corners)
        for bit in (1, 2, 4):
            for a in range(8):
                if not a & bit:
                    canvas.rod(seen[a], seen[a | bit], EDGE, rgb("#7A5238"))
    return canvas.strip()[:, VIEW[0] : VIEW[2]]


def scene(frame: int) -> tuple[np.ndarray, float] | None:
    """The picture of the frame, and how strongly it shows."""
    if frame < CARD:
        shown = min((frame - 7) / 16, (CARD - frame) / 12)
        return (flat_crystal(frame), smooth(shown)) if shown > 0 else None
    picture = solid(frame, boxed=frame >= BOXED)
    if (new := smooth((frame - BOXED + 1) / 6)) < 1 and frame >= BOXED:
        picture = new * picture + (1 - new) * solid(frame, boxed=False)
    dim = 0.25 * smooth((frame - CARD) / 11)
    return picture, dim + 0.75 * smooth((frame - 257) / 11)


# Texts and charts.

SITE_NOTES = tuple(
    caption(f"{name} · {n} vecinos de carga opuesta")
    for name, n in zip(KINDS, (3, 4, 5, 6), strict=True)
)
BARS_AT = (269, 454.6, 640, 825.7)
LENGTH = 20  # ns
LIMIT = 488  # ps

TABLE = (
    ("Sistema", f"{SIDE**3} iones"), ("", f"{COUNT} aguas"), ("Iones", "Joung-Cheatham"),
    ("Agua", "SPC/E"), ("Caja", "6.65 nm, NPT"), ("Temp.", "300 K"), ("Paso", "4 fs"),
    ("Guardado", "cada 0.2 ps"),
)  # fmt: skip


def head() -> str:
    count = int(np.isfinite(salt_data.exits()).sum())
    corners = np.array([(26, 26), (1054, 26), (1054, 1895), (26, 1895), (26, 26)])
    return curve(corners, BORDER, 1.4) + titled(
        f"Cómo se disuelve la sal: {count} de {SIDE**3} iones en {LENGTH} ns", 42.7, 118
    )


def tall(value: float) -> float:
    return CHART.base - 2.735 * value


def bar_axes() -> str:
    ys = [(tall(v), f"*{v}*") for v in (0, 50, 100)]
    xs = [(x, "") for x in BARS_AT]
    names = [
        level(1617, 30, color, f"*{name}*", x=x)
        for x, name, color in zip(BARS_AT, KINDS, COLORS, strict=True)
    ]
    axes = film.axes(xs, ys, "", "iones", (52, 1428), CHART, 30, 30, 38)
    return shaded(CHART, GROUND) + axes + "".join(names)


def bars(frame: int) -> str:
    marks = []
    for kind, (x, (start, stop)) in enumerate(zip(BARS_AT, STEPS, strict=True)):
        count = int((kinds() == kind).sum())
        if grown := smooth((frame - start) / (stop - start)):
            y = tall(count * grown)
            ends = [
                (x - 56, CHART.base),
                (x - 56, y),
                (x + 56, y),
                (x + 56, CHART.base),
            ]
            marks.append(area(np.array(ends), faded(COLORS[kind], 0.87)))
        if told := smooth((frame - stop) / 5):
            marks.append(
                level(tall(count) - 14, 30, faded(DYES[INK], told), f"*{count}*", x=x)
            )
    return "".join(marks)


def early(time, value) -> np.ndarray:
    x = SMALL.left + np.asarray(time) * (SMALL.right - SMALL.left) / LIMIT
    return np.stack([x, 1568 - 31.1 * np.asarray(value, float)], -1)


def company_axes() -> str:
    xs = [(float(early(t, 0)[0]), f"*{t}*") for t in (0, 200, 400)]
    ys = [
        (float(early(0, v)[1]), f"*{comma(v, 1).removesuffix(',0')}*")
        for v in (0, 2.5, 5, 7.5)
    ]
    out = float(early(salt_data.exits().min(), 0)[0])
    return (
        shaded(SMALL, GROUND)
        + film.axes(xs, ys, "$bold(t)$ (ps)", "número", (62, 1428), SMALL, 30, 30, 38)
        + curve(
            np.array([(out, SMALL.top), (out, SMALL.base)]),
            "#BFA377",
            1.6,
            "(8pt, 6pt)",
        )
        + level(1311, 28, DYES[INK], "*vecinos*", x=168, align="left")
        + level(1348, 28, RUST, "*aguas*", x=168, align="left")
    )


def company_curves(frame: int) -> str:
    times, ions, waters = salt_data.company()
    until = max(2, np.searchsorted(times, min(time_of(frame), LIMIT), "right"))
    smoothed = np.convolve(np.pad(waters, 2, "edge"), np.ones(5) / 5, "valid")
    x = float(early(times[until - 1], 0)[0])
    steps = early(np.repeat(times[:until], 2)[1:], np.repeat(ions[:until], 2)[:-1])
    return (
        curve(steps, DYES[INK], 2.6)
        + curve(early(times[:until], smoothed[:until]), RUST, 2.4)
        + rule(x, SMALL.top, x, SMALL.base, "#8B6B4A", 1.6)
    )


def share(time, value) -> np.ndarray:
    x = CHART.left + np.asarray(time) * (CHART.right - CHART.left) / LENGTH
    return np.stack([x, 1573 - 276.5 * np.asarray(value, float)], -1)


def share_axes() -> str:
    xs = [
        (float(share(t, 0)[0]), f"*{comma(t, 1).removesuffix(',0')}*")
        for t in np.arange(0, 20.1, 2.5)
    ]
    ys = [
        (float(share(0, v)[1]), f"*{name}*")
        for v, name in ((0, "0"), (0.5, "0,5"), (1, "1"))
    ]
    axes = film.axes(
        xs, ys, "$bold(t)$ (ns)", "fracción disuelta", (62, 1428), CHART, 30, 30, 38
    )
    return shaded(CHART, GROUND) + axes


@lru_cache(maxsize=1)
def shares() -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0, LENGTH, 1601)
    return times, salt_data.dissolved(1000 * times)


def share_curves(frame: int) -> str:
    times, values = shares()
    until = max(2, np.searchsorted(times, time_of(frame) / 1000, "right"))
    marks, floor = [], np.inf
    for kind in (3, 2, 1, 0):
        line = share(times[:until], values[:until, kind])
        marks.append(curve(line, COLORS[kind], 2.8))
        x, y = line[-1]
        floor = min(y, floor - 27)
        marks.append(
            level(
                floor + 7,
                25,
                COLORS[kind],
                f"*{KINDS[kind]}*",
                x=min(x + 7, 922),
                align="left",
            )
        )
    return "".join(marks)


def clock(frame: int) -> str:
    time = time_of(frame)
    text = f"t = {time:>7.1f} ps" if frame < SITES else f"t = {time / 1000:>6.2f} ns"
    return mono(212, 37.3, INK, text, 1008, "right")


def left_text() -> tuple[str, str]:
    ion = salt_data.first()
    times, _, waters = salt_data.company()
    after = (times > salt_data.exits()[ion]) & (times < salt_data.exits()[ion] + 100)
    name = '"Na"^+' if SODIUM[ion] else '"Cl"^-'
    place = KINDS[kinds()[ion]]
    article = "del" if place == "interior" else "de una"
    when = round(float(salt_data.exits()[ion]))
    return (
        f'"sale a" t = {when} "ps," {name} "{article} {place}"',
        f"y se lleva {round(waters[after].mean())} aguas en su primera capa",
    )


def first_exits() -> str:
    parts = []
    for kind, name in enumerate(KINDS):
        time = salt_data.exits()[kinds() == kind].min()
        parts.append(
            f"{name} {time:.0f} ps" if np.isfinite(time) else f"{name} ninguna"
        )
    return "primera salida: " + ", ".join(parts)


def totals() -> str:
    out = np.isfinite(salt_data.exits())
    each = ", ".join(
        f"{int(out[kinds() == k].sum())}/{int((kinds() == k).sum())}" for k in range(4)
    )
    return f'"en {LENGTH} ns: {each}"'


@lru_cache(maxsize=1)
def cues() -> list[tuple]:
    leaves, takes = left_text()
    potential = "U = 1/(4 pi epsilon_0) sum_(i<j) (q_i q_j)/r_(i j)"
    lattice = 'E = -M e^2/(4 pi epsilon_0 r_0) = -861 "kJ/mol"'
    charges = f'$q_"Na" = +e, quad q_"Cl" = -e, quad r_0 = {decimal(SPACING, 3)} "nm"$'
    madelung = f"$M = {decimal(1.748, 3)}$, la constante de Madelung de la sal gema"
    count = f'n_i = \\# {{ j : r_(i j) < R_c }}, quad R_c = {decimal(salt_data.NEAR, 2)} "nm"'
    ends = FRAMES + 60
    plain = [
        (1, ends, 12, head()),
        (12, 34, 8, caption(f"NaCl · sal gema · 6 × 6 × 6 = {SIDE**3} iones")),
        (35, 74, 6, SITE_NOTES[0]),
        (75, 114, 6, SITE_NOTES[1]),
        (115, 154, 6, SITE_NOTES[2]),
        (155, CARD, 6, SITE_NOTES[3]),
        (8, 98, 10, rust(45, potential) + grey(charges)),
        (112, 212, 10, rust(45, lattice) + grey(madelung)),
        (8, CARD, 12, bar_axes()),
        (CARD + 5, 266, 10, card("NaCl en agua SPC/E · 216 iones · 300 K")),
        (270, SITES, 10, caption("Na#super[+] morado · Cl#super[−] verde · el que se suelta, teja")),
        (272, SITES, 10, company_axes() + table(TABLE)),
        (278, 407, 10, rust(46, count) + grey("vecinos de carga opuesta: 6 dentro, 3 en una esquina")),
        (412, 534, 10, rust(48, leaves) + grey(takes)),
        (SITES, ends, 10, caption("el color: el sitio del que salió cada ion")),
        (SITES + 2, ends, 10, share_axes()),
        (552, 742, 10, rust(48, '"esquina" -> "arista" -> "cara" -> "interior"') + grey(first_exits())),
        (746, ends, 10, rust(48, totals()) + grey("esquinas, aristas, caras e interior")),
    ]  # fmt: skip
    return [(a, b, ramp, partial(str, dyed(marks))) for a, b, ramp, marks in plain]


MOVING = (
    (STEPS[0][0], CARD, bars),
    (FILM + 2, SITES, clock),
    (274, SITES, company_curves),
    (SITES, FRAMES + 60, clock),
    (SITES + 4, FRAMES + 60, share_curves),
)


def page(frame: int) -> np.ndarray:
    moving = [
        (start, stop, lambda now, draw=draw: dyed(draw(now)))
        for start, stop, draw in MOVING
    ]
    return compose(frame, FRAMES, scene(frame), VIEW, cues(), moving, paper=PAPER)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [page(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


def main() -> None:
    film.command("salt", reel, __doc__, FRAMES / FPS, crf=22)


if __name__ == "__main__":
    main()

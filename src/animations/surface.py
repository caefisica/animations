"""Render the surface tension reel: `python -m animations.surface [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial
from itertools import pairwise

import numpy as np

from animations import film
from animations.film import INK, Frame, decimal
from animations.lab_page import (
    CHART,
    NAVY,
    RUST,
    SMALL,
    SOFT,
    Sheet,
    arrow,
    both,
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
from animations.surface_data import gamma, heights, liquid, profile, real, run
from animations.surface_sim import BEST, BOX, COUNT, WARMTHS
from animations.typeset import level
from animations.video import FPS, paint_all

SECONDS = 36
LAST = SECONDS * FPS - 1
COLORS = {
    "TIP3P": "#D99A26",
    "SPC/E": "#25735F",
    "TIP4P-Ew": "#385FA8",
    "OPC": "#6B3F8F",
    BEST: "#B35A36",
}

# Scenes end at these frames.
SKETCH, FILM, MODELS_END, BARS, END = 240, 514, 656, 804, LAST + 100
CARD = (243, 298)
START, FRAME_PS = 300, 2
WARM = {kelvin: round(808 + 38.8 * i) for i, kelvin in enumerate(WARMTHS)}


def across(value, low: float, high: float, frame: Frame = CHART):
    return frame.left + (value - low) / (high - low) * (frame.right - frame.left)


# The sketch: a slab of molecules and the forces on two of them.

EDGE = (142, 278, 936, 936)  # left, top, right, bottom of the dashed box
RADIUS = 11.3
TOP, ROW = 502, 28.6
CENTER, RIM = (413, 618), (606, 503)


@lru_cache(maxsize=1)
def crowd() -> np.ndarray:
    rng = np.random.default_rng(12)
    spots = [
        (163 + 14 * (1 - row % 2) + 32.8 * column, TOP + ROW * row)
        for row in range(9)
        for column in range(24 - (row % 2 == 0))
    ]
    return np.array(spots) + rng.uniform(-3.4, 3.4, (len(spots), 2))


def slab_sketch(frame: int) -> str:
    marks = []
    for x, y in crowd():
        order = (frame - 3) / 12 - 1.6 * (x - 163) / 780
        if (seen := smooth(order)) > 0.01:
            color = faded(INK, seen)
            marks.append(circle((x, y), RADIUS, f'stroke: 1.5pt + rgb("{color}")'))
    return "".join(marks)


def pulls(frame: int) -> str:
    """The neighbours pull evenly inside, and only inwards at the surface."""
    seen = smooth(min((frame - 47) / 9, (118 - frame) / 13))
    if not seen:
        return ""
    dark, red = faded("#111418", seen), faded("#B34A20", seen)
    marks = []
    for center, turns, color in (
        (CENTER, (0, 60, 120, 180, 240, 300), dark),
        (RIM, (-4, 55, 114, 184), red),
    ):
        for turn in np.radians(turns):
            tip = np.array(center) + 58 * np.array([np.cos(turn), np.sin(turn)])
            marks.append(arrow(center, tip, color, 3.4, 13))
        marks.append(circle(center, 15.5, f'fill: rgb("{color}")'))
    grown = smooth((frame - 76) / 12)
    marks.append(arrow((652, 496), (652, 496 + 98 * grown), red, 5.5, 22))
    return "".join(marks)


def pressures(frame: int) -> str:
    marks = []
    if first := smooth((frame - 114) / 10):
        color = faded(NAVY, first)
        marks.append(level(447, 40, color, "$bold(P_N)$", x=249))
        marks += [both((248, 502 + 55.5 * i), (0, 21), color) for i in range(5)]
    if second := smooth((frame - 134) / 12):
        color = faded("#B34A20", second)
        marks.append(level(447, 40, color, "$bold(P_T)$", x=805))
        for i in range(9):
            deep = min(i, 8 - i)
            reach = (14, 20, 25)[min(deep, 2)]
            marks.append(both((805, 503 + 27.6 * i), (reach, 0), color))
    if skin := smooth((frame - 186) / 12):
        color = faded("#B34A20", skin)
        for y, low in ((492, 462), (727, 777)):
            marks.append(rule(150, y, 928, y, color, 3))
            marks.append(level(low, 38, color, "$bold(gamma)$", x=452))
    return "".join(marks)


def empty() -> str:
    left, top, right, bottom = EDGE
    corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
    line = curve(np.array(corners, float), "#C4CAD2", 1.8, "(8pt, 6pt)")
    return line + "".join(level(y, 31, "#7B828B", "*vacío*") for y in (395, 836))


# The first chart: the density of the sketch and where the pressures differ.

REST = 1569
UNIT = 257  # px for 1


def ideal(z: np.ndarray) -> np.ndarray:
    return (np.tanh((z + 1.5) / 0.22) - np.tanh((z - 1.5) / 0.22)) / 2


def uneven(z: np.ndarray) -> np.ndarray:
    return 0.85 * sum(np.exp(-(((z - at) / 0.17) ** 2)) for at in (-1.5, 1.5))


def ideal_axes() -> str:
    xs = [(across(z, -3, 3), f"*{str(z).replace('-', '−')}*") for z in range(-3, 4)]
    ys = [
        (REST - UNIT * v, f"*{comma(v, 1) if v % 1 else int(v)}*") for v in (0, 0.5, 1)
    ]
    return film.axes(xs, ys, "$bold(z)$ (nm)", "", (0, 0), CHART, 30, 30, 38)


def traced(shape, until: float) -> np.ndarray:
    z = np.linspace(-3, 3, 300)
    z = z[: max(2, round(300 * np.clip(until, 0, 1)))]
    return np.column_stack([across(z, -3, 3), REST - UNIT * shape(z)])


def ideal_curves(frame: int) -> str:
    marks = []
    if frame > 131:
        if full := smooth((frame - 192) / 18):
            whole = traced(uneven, 1)
            half = len(whole) // 2
            for part in (whole[:half], whole[half:]):
                marks.append(area(part, faded(RUST, 0.24 * full)))
            for z in (-1.5, 1.5):
                x = across(z, -3, 3)
                marks.append(level(1494, 28, faded(RUST, full), "$bold(gamma)$", x=x))
        marks.append(curve(traced(uneven, (frame - 129.5) / 34), RUST, 3))
    if frame > 16:
        marks.insert(0, curve(traced(ideal, (frame - 15.3) / 41.4), INK, 3))
    return "".join(marks)


# The simulation: every molecule of the slab, in a box that turns.

SCALE = 85.7  # px per nm
VIEW = (190, 262, 890, 958)  # left, top, right, bottom of the picture on the page
CENTRE = 607
TILT = np.radians(8.3)  # seen from below
TALL = 5.55  # nm of the box that is drawn
SKIN = 0.06  # share of the molecules in color at each surface


def turn(frame: int) -> float:
    return np.radians(15.3 + 34.7 * smooth((frame - START) / 500))


def seen_from(points: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Where points in nm fall on the picture, and how near they are."""
    x = points[..., 0] * np.cos(angle) - points[..., 1] * np.sin(angle)
    near = points[..., 0] * np.sin(angle) + points[..., 1] * np.cos(angle)
    up = points[..., 2] * np.cos(TILT) + near * np.sin(TILT)
    flat = np.stack([540 - VIEW[0] + SCALE * x, CENTRE - VIEW[1] - SCALE * up], -1)
    return flat, near


def edges(angle: float) -> list[tuple[float, np.ndarray]]:
    """The twelve edges of the box and how near each one is."""
    half = np.array([BOX[0], BOX[1], TALL]) / 2
    corners = half * np.array(
        [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    )
    flat, near = seen_from(corners, angle)
    return [
        (near[[a, a | bit]].mean(), flat[[a, a | bit]])
        for bit in (1, 2, 4)
        for a in range(8)
        if not a & bit
    ]


def slab_picture(shot: np.ndarray, angle: float) -> np.ndarray:
    """The slab on paper, as (height, width, 3) floats."""
    z = heights(shot)
    middle = np.column_stack([shot[:, 0, :2] % BOX[:2] - BOX[:2] / 2, z])
    flat, near = seen_from(middle[:, None] + shot - shot[:, :1], angle)
    rank = np.argsort(np.argsort(z)) / len(z)
    skin = (rank < SKIN) | (rank >= 1 - SKIN)
    sheet = Sheet(VIEW)

    def frame_of(front: bool) -> None:
        for close, (a, b) in edges(angle):
            if (close > 0) == front:
                for width, color in ((5.2, "#43474D"), (2, "#6B7077")):
                    sheet.stroke(a, b, width, color)
                    for end in (a, b):
                        sheet.disc(end, width / 2, color)

    frame_of(front=False)
    for i in np.argsort(near[:, 0]):
        sheet.molecule(flat[i], skin[i])
    frame_of(front=True)
    return sheet.picture()


def moment(frame: int) -> int:
    return int(np.clip(frame - START, 0, BARS - START))


def warmth(frame: int) -> int:
    return [k for k, start in WARM.items() if frame >= start or k == WARMTHS[0]][-1]


def scene(frame: int) -> tuple[np.ndarray, float] | None:
    """The picture of the simulation, and how strongly it shows."""
    if frame < CARD[0]:
        return None
    if frame < WARM[WARMTHS[0]]:
        shot = run(BEST)["shots"][moment(frame)]
        shown = 0.25 * smooth((frame - CARD[0]) / 11)
        return slab_picture(shot, turn(frame)), shown + 0.75 * smooth(
            (frame - 291) / 11
        )
    kelvin = warmth(frame)
    new = frame - WARM[kelvin]
    picture = slab_picture(run(BEST, kelvin)["shots"][new], turn(frame))
    if new < 5 and kelvin != WARMTHS[0]:
        colder = WARMTHS[WARMTHS.index(kelvin) - 1]
        late = frame - WARM[colder]
        old = slab_picture(run(BEST, colder)["shots"][late], turn(frame))
        picture = old + smooth((new + 1) / 6) * (picture - old)
    return picture, 1


# Text and charts of the simulation.


def head() -> str:
    value = decimal(gamma(BEST)[0], 1)
    return titled(f"Tensión superficial del agua: $gamma = {value}$ mN/m")


def clock(frame: int) -> str:
    if frame < WARM[WARMTHS[0]]:
        text = f"t = {FRAME_PS * moment(frame):>6} ps"
    else:
        text = f"T = {warmth(frame):>4} K"
    return mono(212, 37.3, INK, text, 1008, "right")


def dense(value):
    """Height on the page of a density in kg/m³."""
    return 1574 - 0.2405 * np.asarray(value)


def density_axes(frame: Frame, wide: float, ticks: Sequence[int]) -> str:
    xs = [
        (across(z, -wide, wide, frame), f"*{str(z).replace('-', '−')}*") for z in ticks
    ]
    ys = [(float(dense(v)), f"*{v}*") for v in (0, 500, 1000)]
    title = "$bold(rho)$ (kg/m#super[3])"
    return film.axes(xs, ys, "$bold(z)$ (nm)", title, (36, 1428), frame, 30, 30, 38)


WIDE = 3.45


def film_axes() -> str:
    skins = "".join(
        shaded(SMALL, "#DBC9C8", *(across(z, -WIDE, WIDE, SMALL) for z in ends))
        for ends in ((-2.3, -1.62), (1.62, 2.3))
    )
    return shaded(SMALL) + skins + density_axes(SMALL, WIDE, (-2, 0, 2))


@lru_cache(maxsize=1)
def counted() -> tuple[np.ndarray, np.ndarray]:
    """Density of each picture, and the mean of the pictures up to it."""
    bins = np.linspace(-WIDE, WIDE, 70)
    shots = run(BEST)["shots"][: FILM - START + 1]
    each = np.array([np.histogram(heights(shot), bins)[0] for shot in shots])
    each = each * 18.0153 / 602.214 * 1000 / (BOX[0] * BOX[1] * (bins[1] - bins[0]))
    return each, np.cumsum(each, 0) / np.arange(1, len(each) + 1)[:, None]


def film_curves(frame: int) -> str:
    now, mean = (line[min(moment(frame), FILM - START)] for line in counted())
    x = np.linspace(SMALL.left, SMALL.right, 2 * len(now) + 1)[1::2]
    noisy = np.column_stack([x, np.maximum(dense(now), SMALL.top)])
    return curve(noisy, "#8C9299", 1.3) + curve(
        np.column_stack([x, dense(mean)]), INK, 3
    )


TABLE = (
    ("Sistema", f"{COUNT} aguas"), ("Modelo", BEST), ("Caja", "4 x 4 x 12 nm"), ("Coulomb", "PME, rc 1.0 nm"),
    ("LJ", "PME, rc 1.0 nm"), ("Termost.", "Langevin"), ("Paso", "4 fs"), ("Simulado", "8 ns"),
)  # fmt: skip


def models_axes() -> str:
    return shaded(CHART) + density_axes(CHART, 3.2, range(-3, 4))


def model_curves(frame: int) -> str:
    marks = []
    for i, (name, color) in enumerate(COLORS.items()):
        if new := smooth((frame - 518 - 18 * i) / 10):
            z, density = profile(name)
            inside = np.abs(z) <= 3.2
            line = np.column_stack([across(z, -3.2, 3.2), dense(density)])[inside]
            marks.append(curve(line, faded(color, new), 2.6))
            marks.append(
                level(
                    1294 + 32.7 * i,
                    27,
                    faded(color, new),
                    f"*{name}*",
                    x=936,
                    align="right",
                )
            )
    return "".join(marks)


def pulled(value):
    """Height on the page of a tension in mN/m, in the bar chart."""
    return CHART.base - 3.6 * np.asarray(value)


BARS_AT = {name: 245 + 150.3 * i for i, name in enumerate(COLORS)}
REAL = float(real(300))


def bar_axes() -> str:
    ys = [(float(pulled(v)), f"*{v}*") for v in (0, 25, 50, 75)]
    marks = [
        shaded(CHART),
        film.axes([], ys, "", "$bold(gamma)$ (mN/m)", (60, 1428), CHART, 30, 30, 38),
    ]
    marks += [
        level(1616, 25, COLORS[name], f"*{name}*", x=x) for name, x in BARS_AT.items()
    ]
    return "".join(marks)


def bars(frame: int) -> str:
    marks = []
    for i, (name, x) in enumerate(BARS_AT.items()):
        value, error = gamma(name)
        if tall := value * smooth((frame - 679 - 14.4 * i) / 42):
            y = float(pulled(tall))
            corners = [
                (x - 46, CHART.base),
                (x - 46, y),
                (x + 46, y),
                (x + 46, CHART.base),
            ]
            marks.append(area(np.array(corners), COLORS[name]))
        if told := smooth((frame - 720 - 14.4 * i) / 5):
            low, high = pulled(value - error), pulled(value + error)
            ink = faded(INK, told)
            marks.append(rule(x, low, x, high, ink, 2))
            marks += [rule(x - 7, y, x + 7, y, ink, 2) for y in (low, high)]
            number = f"*{comma(value, 1)}*"
            marks.append(level(float(high) - 12, 27, ink, number, x=x))
    y = float(pulled(REAL))
    marks.append(film.dashed((CHART.left, y), (CHART.right, y), "#3C4148"))
    marks.append(level(y - 12, 28, SOFT, "*exp.*", x=164, align="left"))
    return "".join(marks)


def warm_at(kelvin, value) -> np.ndarray:
    x = across(np.asarray(kelvin, float), 226, 600.5)
    return np.stack([x, CHART.base - 3.52 * np.asarray(value)], -1)


def warm_axes() -> str:
    xs = [(float(warm_at(k, 0)[0]), f"*{k}*") for k in range(250, 601, 50)]
    ys = [(float(warm_at(250, v)[1]), f"*{v}*") for v in (0, 25, 50, 75)]
    kelvin = np.linspace(231, 600, 120)
    return (
        shaded(CHART)
        + film.axes(
            xs,
            ys,
            "$bold(T)$ (K)",
            "$bold(gamma)$ (mN/m)",
            (60, 1428),
            CHART,
            30,
            30,
            38,
        )
        + curve(warm_at(kelvin, real(kelvin)), "#7F868E", 2.2, "(11pt, 7pt)")
        + level(1494, 26, "#7F868E", "*experimento*", x=936, align="right")
    )


def warm_points(frame: int) -> str:
    spots = {k: warm_at(k, gamma(BEST, k)[0]) for k in WARMTHS}
    marks = []
    now = warmth(frame)
    here = [k for k in WARMTHS if k <= now]
    for one, two in pairwise(here):
        seen = smooth((frame - WARM[two] + 1) / 6)
        marks.append(curve(np.array([spots[one], spots[two]]), faded(RUST, seen), 2.2))
    for kelvin in here:
        new = smooth((frame - WARM[kelvin] + 1) / 6)
        old = kelvin != now
        style = f'fill: rgb("{faded(RUST, new)}")'
        if not old:
            style += f', stroke: 2pt + rgb("{faded(INK, new)}")'
        marks.append(circle(spots[kelvin], 5.5 if old else 9, style))
    return "".join(marks)


def told(kelvin: int) -> str:
    value = comma(gamma(BEST, kelvin)[0], 1)
    return caption(f"{BEST} · $bold(T)$ = {kelvin} K · $bold(gamma)$ = {value} mN/m")


def slope() -> str:
    values = [gamma(BEST, k)[0] for k in WARMTHS]
    fall = -np.polyfit(WARMTHS, values, 1)[0]
    return rust(
        47, f'upright(d) gamma\\/upright(d) T = -{decimal(float(fall), 2)} "mN/(m K)"'
    )


def range_told() -> str:
    first, last = (round(gamma(BEST, k)[0]) for k in (WARMTHS[0], WARMTHS[-1]))
    return grey(f"$gamma$: {first} $->$ {last} mN/m de {WARMTHS[0]} a {WARMTHS[-1]} K")


def best_told() -> str:
    value, error = gamma(BEST)
    return rust(
        47,
        f'gamma_"{BEST}" = {decimal(value, 1)} plus.minus {decimal(error, 1)} "mN/m"',
    )


# (start, stop, frames to come, marks)
CUES = (
    (2, END, 12, head),
    (4, SKETCH, 22, empty),
    (2, 46, 11, lambda: caption("agua líquida · vacío a los dos lados")),
    (47, 103, 5, lambda: caption("dentro $bold(sum F = 0)$ · en la superficie, hacia dentro")),
    (104, 187, 5, lambda: caption("$bold(P_N)$ igual en todas partes · $bold(P_T)$ cae en la superficie")),
    (188, SKETCH, 5, lambda: caption("dos superficies · 2$bold(gamma)$")),
    (8, 109, 9, lambda: rust(47, "gamma = 1/2 integral [P_N (z) - P_T (z)] thin dif z")),
    (8, 109, 9, lambda: grey("el $1/2$: la placa tiene dos superficies")),
    (115, SKETCH, 9, lambda: rust(47, "gamma = L_z/2 [P_(z z) - (P_(x x) + P_(y y))/2]")),
    (115, SKETCH, 9, lambda: grey("$L_z = 12$ nm, #h(0.4em) $P_(alpha alpha)$ del tensor de presión")),
    (2, SKETCH, 14, ideal_axes),
    (49, SKETCH, 11, lambda: level(1375, 34, INK, "$bold(rho\\/rho_ell)$")),
    (158, SKETCH, 11, lambda: level(1371, 36, RUST, "$bold(P_N - P_T)$", x=862)),
    (*CARD, 11, lambda: card("agua TIP4P/2005 · placa de 4 × 4 nm · 300 K")),
    (299, BARS, 5, lambda: caption(f"{BEST} · 300 K · vacío arriba y abajo")),
    (311, 508, 10, lambda: rust(44, f'rho_ell = {round(liquid(BEST))} thin "kg/m"^3 #h(1.1em) "entre dos interfaces"')),
    (311, 508, 10, lambda: grey("en teja: el 6 % de arriba y el de abajo")),
    (300, FILM, 13, film_axes),
    (300, FILM, 13, lambda: table(TABLE)),
    (512, 641, 8, lambda: rust(47, '"5 modelos de agua, la misma placa"')),
    (512, 641, 8, lambda: grey("cada uno ajustado a otra propiedad del agua")),
    (511, MODELS_END, 9, models_axes),
    (672, BARS, 9, best_told),
    (672, BARS, 9, lambda: grey(f"agua real: {comma(REAL, 1)} mN/m")),
    (660, BARS, 12, bar_axes),
    *((start, WARM.get(k + 50, END), 1, partial(told, k)) for k, start in WARM.items()),
    (812, 941, 9, lambda: rust(46, 'gamma = B tau^mu (1 + b tau), #h(1.1em) tau = 1 - T\\/T_c')),
    (812, 941, 9, lambda: grey('$B = 235","8$ mN/m, $mu = 1","256$, $b = -0","625$, $T_c = 647$ K')),
    (948, END, 11, slope),
    (948, END, 11, range_told),
    (810, END, 12, warm_axes),
)  # fmt: skip

MOVING = (
    (3, SKETCH, slab_sketch),
    (47, 126, pulls),
    (114, SKETCH, pressures),
    (16, SKETCH, ideal_curves),
    (START, BARS, clock),
    (302, FILM, film_curves),
    (518, MODELS_END, model_curves),
    (664, BARS, bars),
    (WARM[WARMTHS[0]], END, clock),
    (814, END, warm_points),
)


def paint(frame: int) -> np.ndarray:
    return compose(frame, LAST, scene(frame), VIEW, CUES, MOVING)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("surface", reel, __doc__, SECONDS)

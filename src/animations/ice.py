"""Render the growing ice reel: `python -m animations.ice [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial

import numpy as np
from PIL import Image, ImageDraw

from animations import canvas, film, typeset
from animations.film import BLUE, INK, NOTE, Frame, decimal
from animations.ice_growth import FOLDER, LONG, MOLECULES, RUNS, SHORT, SHOWN
from animations.ice_order import CUBIC, EDGE, HEXAGONAL, LIQUID
from animations.marks import area, circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 30
LAST = SECONDS * FPS - 1
NAVY, PALE, FAINT = "#1D3F86", "#808080", "#949494"
BLUES = {HEXAGONAL: "#234F9C", CUBIC: "#A8452A", EDGE: "#86A5D6", LIQUID: "#A3A6AB"}
NAMES = {HEXAGONAL: "hielo Ih", CUBIC: "Ic", EDGE: "interfaz", LIQUID: "líquido"}
SHADE = "#E9EDF5"
MELTING = 270  # K, TIP4P/Ice

# Scenes end at these frames.
SKETCH, FILM, END = 208, 599, LAST + 100
CARD = (216, 268)
GROWS = (290, 590)
SWEEPS = {kelvin: 600 + 75 * i for i, kelvin in enumerate(RUNS)}

CURVE = Frame(158, 937, 1275, 1581)
COUNT = Frame(158, 638, 1275, 1581)
SPEEDS = Frame(158, 937, 1275, 1581)


# The sketch: one layer of ice seen along its c axis.

BOND = 57.75  # px
LEFT, TOP = 190, 290
ROWS, FRONT = 8, 3  # the liquid starts at this column
HINGE = 0.36  # where a hydrogen sits on its bond
APPEAR, BONDS, PROTONS, RING = (2, 24), (25, 46), (56, 74), (95, 127)
MELT, FREEZE = (129, 152), (170, 197)


@lru_cache(maxsize=1)
def lattice() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oxygens, bonds from donor to acceptor, and places in the liquid."""
    step = np.sqrt(3) * BOND
    sites = np.array(
        [
            (LEFT + step * (column + row % 2 / 2), TOP + 1.5 * BOND * row + low)
            for row in range(ROWS)
            for low in ((0, BOND) if row < ROWS - 1 else (0,))
            for column in range(8 - row % 2)
        ]
    )
    gaps = np.linalg.norm(sites[:, None] - sites[None], axis=-1)
    bonds = np.argwhere(np.triu(np.abs(gaps - BOND) < 1))
    rng = np.random.default_rng(4)
    flip = rng.random(len(bonds)) < 0.5
    bonds[flip] = bonds[flip, ::-1]
    # Bernal and Fowler: nobody gives, or takes, more than two hydrogens.
    for _ in range(10_000):
        given, taken = (np.bincount(end, minlength=len(sites)) for end in bonds.T)
        wrong = np.flatnonzero((given[bonds[:, 0]] > 2) | (taken[bonds[:, 1]] > 2))
        if not len(wrong):
            break
        one = rng.choice(wrong)
        bonds[one] = bonds[one, ::-1]
    wet = sites[:, 0] > LEFT + step * (FRONT + 0.6)
    away = rng.normal(0, 26, sites.shape) * wet[:, None]
    return sites, bonds, sites + np.clip(away, -52, 52)


def molten(frame: int) -> np.ndarray:
    """How far each oxygen has left its place, from 0 to 1."""
    sites, _, loose = lattice()
    wet = np.any(sites != loose, axis=1)
    across = (sites[:, 0] - sites[wet, 0].min()) / np.ptp(sites[wet, 0])
    start, stop = FREEZE
    away = smooth((frame - MELT[0]) / (MELT[1] - MELT[0]))
    back = (frame - start) / (stop - start) * 1.45 - across
    return wet * away * np.array([1 - smooth(share / 0.45) for share in back])


def sketch(frame: int) -> str:
    sites, bonds, loose = lattice()
    free = molten(frame)
    phase = np.arange(len(sites))[:, None] * np.array([2.4, 1.7])
    sway = 9 * np.sin(phase + frame * np.array([0.11, 0.13]))
    now = sites + free[:, None] * (loose + sway - sites)
    marks = []
    if ring := smooth(min(frame - RING[0], RING[1] - frame + 8) / 9):
        middle = np.array([LEFT + 2 * np.sqrt(3) * BOND, TOP + 5 * BOND])
        turns = np.pi * (np.arange(7) / 3 + 1 / 6)
        corners = middle + BOND * np.column_stack([np.cos(turns), np.sin(turns)])
        marks.append(area(corners, faded("#D5DCEE", ring)))
        marks.append(curve(corners, faded("#3D5C9E", ring), 3.5))
    drawn = smooth((frame - BONDS[0]) / (BONDS[1] - BONDS[0]))
    # A bond pales as its molecules leave, and is gone when both are far.
    held = drawn * (1 - np.clip(1.15 * np.maximum(*free[bonds.T]), 0, 1))
    for (a, b), seen in zip(bonds, held, strict=True):
        if seen > 0.01:
            marks.append(rule(*now[a], *now[b], faded(INK, seen), 2))
    for i, ((a, b), seen) in enumerate(zip(bonds, held, strict=True)):
        order = (frame - PROTONS[0]) / (PROTONS[1] - PROTONS[0]) * 2 - i / len(bonds)
        if (seen := seen * smooth(order)) > 0.01:
            at = now[a] + HINGE * (now[b] - now[a])
            marks.append(circle(at, 4.2, f'fill: rgb("{faded("#B4492B", seen)}")'))
    for at, away in zip(now, free, strict=True):
        order = (frame - APPEAR[0]) / 9 - 1.4 * (at[0] - LEFT) / 700
        if (seen := smooth(order)) > 0.01:
            color = mixed(BLUES[HEXAGONAL], BLUES[LIQUID], away)
            style = f'fill: rgb("{faded(color, seen)}"), stroke: 1.5pt + rgb("{faded(INK, seen)}")'
            marks.append(circle(at, 6.8, style))
    return "".join(marks)


def mixed(one: str, other: str, share: float) -> str:
    a, b = (np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) for c in (one, other))
    return "#" + "".join(f"{round(x):02X}" for x in a + share * (b - a))


# The simulation, seen along the c axis: a slab, twice, one above the other.

SCALE = 73.6  # px per nm
FINE = 3
BOX = (120, 300, 960, 920)  # left, top, right, bottom of the picture on the page
SLAB = (0.4, 0.6)  # share of the depth that is drawn
LINK = 0.33  # nm, longest hydrogen bond drawn


@lru_cache(maxsize=4)
def run(kelvin: int) -> dict[str, np.ndarray]:
    with np.load(FOLDER / f"growth-{kelvin}.npz") as data:
        return dict(data)


@lru_cache(maxsize=2)
def slab(kelvin: int, count: int, index: int) -> np.ndarray:
    """The molecules on paper, as (height, width, 3) floats."""
    data = run(kelvin)
    bodies, kinds = data[f"bodies{count}"][index], data[f"kinds{count}"][index]
    tall, deep, wide = data["boxes"][0]
    depth = bodies[:, 0, 1] / deep
    inside = (depth > SLAB[0]) & (depth < SLAB[1])
    bodies, kinds = bodies[inside], kinds[inside]
    bodies = np.concatenate([bodies, bodies + (tall, 0, 0)])
    kinds = np.concatenate([kinds, kinds])
    width, height = FINE * (BOX[2] - BOX[0]), FINE * (BOX[3] - BOX[1])
    image = Image.new("RGB", (width, height), tuple(int(c) for c in canvas.PAPER))
    pen = ImageDraw.Draw(image)

    scale = FINE * SCALE
    flat = bodies[:, :, (2, 0)] - (wide / 2, tall)
    flat = flat * scale + (width / 2, height / 2)
    order = np.argsort(bodies[:, 0, 1])
    links = bonds(bodies[:, 0], kinds)
    behind = bodies[links, 0, 1].mean(1)

    def stroke(a, b, thick: float, color: str) -> None:
        pen.line([*a, *b], fill=color, width=round(FINE * thick))

    def disc(at, radius: float, color: str) -> None:
        r = FINE * radius
        pen.ellipse([at[0] - r, at[1] - r, at[0] + r, at[1] + r], fill=color)

    for layer in np.array_split(order, 4):
        low, high = bodies[layer[[0, -1]], 0, 1]
        here = (
            links[(behind >= low) & (behind < high)]
            if layer[-1] != order[-1]
            else links[behind >= low]
        )
        for a, b in here:
            stroke(flat[a, 0], flat[b, 0], 7.8, "#1C2747")
        for a, b in here:
            kind = min(kinds[a], kinds[b])
            stroke(flat[a, 0], flat[b, 0], 4.2, mixed(BLUES[kind], "#FFFFFF", 0.45))
        for i in layer:
            solid = kinds[i] > LIQUID
            if not solid:
                for hydrogen in flat[i, 1:]:
                    stroke(flat[i, 0], hydrogen, 2, "#33363C")
            disc(flat[i, 0], 5.4 if solid else 4.2, "#1C2747" if solid else "#33363C")
            disc(flat[i, 0], 3.9 if solid else 2.9, BLUES[kinds[i]])
    small = image.resize((width // FINE, height // FINE), Image.Resampling.BOX)
    return np.asarray(small, float)


def bonds(sites: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Pairs of neighbours that both belong to the crystal or its edge."""
    solid = np.flatnonzero(kinds > LIQUID)
    gaps = np.linalg.norm(sites[solid, None] - sites[None, solid], axis=-1)
    return solid[np.argwhere(np.triu(gaps < LINK, 1))]


def scene(frame: int) -> tuple[np.ndarray, float] | None:
    """The picture of the simulation, and how strongly it shows."""
    if frame < CARD[0]:
        return None
    if frame < FILM:
        start, stop = GROWS
        share = np.clip((frame - start) / (stop - start), 0, 1)
        seen = 0.25 * smooth((frame - CARD[0]) / 11)
        seen += 0.75 * smooth((frame - 257) / 12)
        return slab(SHOWN, LONG, round(share * (LONG - 1))), seen
    kelvin = sweep(frame)
    index = min(frame - SWEEPS[kelvin], SHORT - 1)
    return slab(kelvin, SHORT, index), 1


def sweep(frame: int) -> int:
    return [
        kelvin for kelvin, start in SWEEPS.items() if frame >= start or start == 600
    ][-1]


# Text and charts.


def pace(kelvin: int, digits: int = 1) -> str:
    return comma(float(run(kelvin)["speed"]), digits)


def fastest() -> int:
    return max(RUNS, key=lambda kelvin: run(kelvin)["speed"])


def head() -> str:
    title = f"Hielo creciendo: {pace(SHOWN)} Å/ns a {SHOWN} K"
    return level(122, 48.5, INK, title, x=73, align="left") + rule(
        72, 171, 1008, 171, "#D4D6DE", 1.8
    )


def theory(kelvin: np.ndarray) -> np.ndarray:
    """Shape of the front speed: diffusion times the push to freeze."""
    gas, heat = 8.314, 5400  # J/(mol K), J/mol melted
    barrier = 25_400  # J/mol, puts the fastest front at 250 K
    push = 1 - np.exp(-heat * (1 - kelvin / MELTING) / (gas * kelvin))
    return np.exp(-barrier / (gas * kelvin)) * np.maximum(push, 0)


def across(value: float, low: float, high: float, frame: Frame) -> float:
    return frame.left + (value - low) / (high - low) * (frame.right - frame.left)


def shaded(frame: Frame) -> str:
    corners = [
        (frame.left, frame.top),
        (frame.right, frame.top),
        (frame.right, frame.base),
        (frame.left, frame.base),
    ]
    return area(np.array(corners), SHADE)


def melting(low: float, high: float) -> str:
    x = across(MELTING, low, high, SPEEDS)
    line = curve(
        np.array([(x, SPEEDS.top), (x, SPEEDS.base)]), "#B9BECB", 1.6, "(5pt, 5pt)"
    )
    return line + level(1303, 30, NOTE, "$bold(T_f)$", x=x - 24)


def theory_axes() -> str:
    xs = [(across(k, 200, 276, CURVE), f"*{k}*") for k in (210, 230, 250, 270)]
    return (
        shaded(CURVE)
        + melting(200, 276)
        + film.axes(
            xs, [], "$bold(T)$ (K)", "$bold(v)$ (Å/ns)", (120, 1428), CURVE, 30, 30, 38
        )
    )


def theory_curve(frame: int) -> str:
    kelvin = np.linspace(276, 200, 200)[
        : 1 + round(199 * np.clip((frame - 49) / 118, 0, 1))
    ]
    if len(kelvin) < 2:
        return ""
    top = theory(np.linspace(240, 260, 200)).max()
    x = across(kelvin, 200, 276, CURVE)
    y = CURVE.base - 245 * theory(kelvin) / top
    return curve(np.column_stack([x, y]), INK, 3)


def count_axes() -> str:
    xs = [(across(t, 0, 40, COUNT), f"*{t}*") for t in range(0, 41, 10)]
    ys = [(tall(n), f"*{n}*") for n in (0, 2000, 4000)]
    all_ice = film.dashed(
        (COUNT.left, tall(MOLECULES)), (COUNT.right, tall(MOLECULES)), "#B9BECB"
    )
    return (
        shaded(COUNT)
        + all_ice
        + film.axes(
            xs,
            ys,
            "$bold(t)$ (ns)",
            "moléculas de hielo",
            (36, 1428),
            COUNT,
            30,
            30,
            36,
        )
    )


def tall(molecules: float) -> float:
    return COUNT.base - molecules / 5200 * (COUNT.base - COUNT.top)


def count(frame: int) -> str:
    ice = run(SHOWN)["ice"]
    share = np.clip((frame - GROWS[0]) / (GROWS[1] - GROWS[0]), 0, 1)
    until = 1 + round(share * (len(ice) - 1))
    if until < 2:
        return ""
    x = across(np.arange(until) / (len(ice) - 1), 0, 1, COUNT)
    line = np.column_stack([x, tall(ice[:until])])
    return curve(line, BLUE, 4) + circle(line[-1], 7, f'fill: rgb("{BLUE}")')


TABLE = (
    ("Sistema", f"{MOLECULES} aguas"), ("Agua", "TIP4P/Ice"), ("Hielo", "Ih, H al azar"), ("Frente", "{11-20}, dos"),
    ("Caja", "3,93 x 3,69 x 10,9"), ("", "nm, NPT (z)"), ("Paso", "4 fs"), ("Simulado", "40 ns por T"), ("Clases", "CHILL+"),
)  # fmt: skip


def table() -> str:
    def cell(text: str) -> str:
        return f'#text(font: "DejaVu Sans Mono")[{text}]'

    return "".join(
        level(1303 + 31 * i, 18, NOTE, cell(text), x=x, align="left")
        for i, row in enumerate(TABLE)
        for x, text in zip((680, 803), row, strict=True)
        if text
    )


def legend() -> str:
    marks = []
    for kind, x in ((HEXAGONAL, 246), (CUBIC, 432), (EDGE, 526), (LIQUID, 711)):
        marks.append(
            circle(
                (x, 981), 8, f'fill: rgb("{BLUES[kind]}"), stroke: 1.5pt + rgb("{INK}")'
            )
        )
        marks.append(
            level(989, 31, "#4C4C4C", f"*{NAMES[kind]}*", x=x + 17, align="left")
        )
    return "".join(marks)


def clock(frame: int) -> str:
    if frame < FILM:
        now = 40 * np.clip((frame - GROWS[0]) / (GROWS[1] - GROWS[0]), 0, 1)
        text = f"t = {comma(now, 1):#>5} ns"
    else:
        kelvin = sweep(frame)
        now = 40 * min((frame - SWEEPS[kelvin]) / (SHORT - 1), 1)
        text = f"T = {kelvin} K###t = {comma(now, 1):#>5} ns"
    text = text.replace("#", "~").replace(" ", "~")
    return level(
        212,
        37.3,
        INK,
        f'#text(font: "DejaVu Sans Mono")[{text}]',
        x=1008,
        align="right",
    )


TALLEST = 1.06


def high(speed: float) -> float:
    scale = max(1.0, *(float(run(kelvin)["speed"]) for kelvin in RUNS)) * TALLEST
    return SPEEDS.base - speed / scale * (SPEEDS.base - SPEEDS.top)


def speed_axes() -> str:
    xs = [(across(k, 222, 276, SPEEDS), f"*{k}*") for k in (230, 240, 250, 260, 270)]
    ys = [(high(v), f"*{comma(v, 1) if v % 1 else int(v)}*") for v in (0, 0.5, 1)]
    return (
        shaded(SPEEDS)
        + melting(222, 276)
        + film.axes(
            xs, ys, "$bold(T)$ (K)", "$bold(v)$ (Å/ns)", (55, 1428), SPEEDS, 30, 30, 38
        )
    )


def speed_at(kelvin: int) -> tuple[float, float]:
    return across(kelvin, 222, 276, SPEEDS), high(float(run(kelvin)["speed"]))


def speeds(frame: int) -> str:
    marks = []
    if joined := np.clip((frame - 846) / 30, 0, 1):
        path = np.array(
            [
                *(speed_at(k) for k in sorted(RUNS)),
                (across(MELTING, 222, 276, SPEEDS), SPEEDS.base),
            ]
        )
        x = path[-1, 0] + joined * (path[0, 0] - path[-1, 0])
        here = np.vstack([(x, np.interp(x, *path.T)), path[path[:, 0] > x]])
        if len(here) > 1:
            marks.append(curve(here, INK, 2.4, "(11pt, 7pt)"))
    for kelvin, start in SWEEPS.items():
        if frame >= start:
            new = smooth((frame - start + 1) / 7)
            old = smooth((frame - start - 75) / 7)
            at = np.array(speed_at(kelvin))
            style = f'fill: rgb("{faded(BLUE, new)}")'
            if old < 0.5:
                style += f', stroke: 2pt + rgb("{faded(INK, new)}")'
            marks.append(circle(at, 10.5 - 3.5 * old, style))
    return "".join(marks)


def caption(text: str) -> str:
    return level(989, 32.5, "#4C4C4C", f"*{text}*")


def grey(text: str) -> str:
    return level(1189, 31.5, FAINT, text)


def told(kelvin: int) -> str:
    return caption(f"{kelvin} K · $bold(v)$ = {pace(kelvin)} Å/ns")


def measured() -> str:
    value = decimal(float(run(SHOWN)["speed"]), 2)
    return formula(
        1060, 48, BLUE, f'v = 1/(2 thin rho_h A) (d N_h)/(d t) = {value} "Å/ns"'
    )


def verdict() -> str:
    best = fastest()
    value = decimal(float(run(best)["speed"]), 1)
    return formula(1060, 49, BLUE, f'v_"máx" = {value} "Å/ns a" {best} "K"')


def lesson() -> str:
    return grey(
        "más frío ya no es más rápido"
        if fastest() > min(RUNS)
        else "más frío, más rápido"
    )


CARD_TEXT = level(640, 55.5, INK, "*DINÁMICA MOLECULAR*") + level(
    694, 27, "#4C4C4C", f"*{MOLECULES} aguas TIP4P/Ice · hielo y líquido · dos frentes*"
)

# (start, stop, frames to come, marks)
CUES = (
    (2, END, 12, head),
    (2, 25, 11, lambda: caption("el hielo visto por su eje $bold(c)$")),
    (26, 56, 5, lambda: caption("cada O, unido a otros tres en el plano y a uno por el eje")),
    (57, 94, 5, lambda: caption("las reglas del hielo: dos H propios por cada O")),
    (95, 127, 5, lambda: caption("anillos de seis: de ahí el hexágono del copo")),
    (128, 167, 5, lambda: caption("a la derecha, agua líquida subenfriada")),
    (168, SKETCH, 5, lambda: caption("el líquido se ordena desde el frente")),
    (10, 122, 7, lambda: formula(1060, 47, BLUE, '"O"−"H" = 0","96 "Å," #h(2.1em) "O" dots.c "O" = 2","76 "Å"')),
    (10, 122, 7, lambda: grey("Bernal y Fowler (1933): dos H propios y dos prestados por cada O")),
    (130, SKETCH, 8, lambda: formula(1060, 46.5, BLUE, "v(T) approx D(T)/ell [1 - upright(e)^(-Delta mu \\/ k_B T)]")),
    (130, SKETCH, 8, lambda: grey("más frío: más empuje $Delta mu$, pero menos difusión $D$")),
    (14, SKETCH, 14, theory_axes),
    (187, SKETCH, 9, lambda: level(1372, 25, BLUE, "*difusión lenta*", x=270)),
    (193, SKETCH, 9, lambda: level(1552, 25, BLUE, "*poco empuje*", x=752)),
    (CARD[0], CARD[1], 11, lambda: CARD_TEXT),
    (268, FILM, 5, legend),
    (269, FILM, 13, count_axes),
    (269, FILM, 13, table),
    (280, 435, 8, lambda: formula(1060, 46, BLUE, 'c_(i j) = ("Re" [bold(upright(q))_3 (i) dot.c bold(upright(q))_3^* (j)])/(|bold(upright(q))_3 (i)| thin |bold(upright(q))_3 (j)|)')),
    (282, 435, 8, lambda: grey("CHILL+: tres enlaces escalonados y uno eclipsado, hielo Ih")),
    (445, FILM, 8, measured),
    (447, FILM, 8, lambda: grey("dos frentes, $A = 3\",\"93 times 3\",\"69$ nm#super[2]")),
    *((start, start + 75 if start < 825 else END, 4, partial(told, kelvin)) for kelvin, start in SWEEPS.items()),
    (600, END, 10, speed_axes),
    (608, 744, 6, lambda: formula(1060, 49, BLUE, f'T = {RUNS[0]} -> {RUNS[-1]} "K," #h(2.1em) T_f approx {MELTING} "K"')),
    (608, 744, 6, lambda: grey(f"subenfriamiento de {MELTING - RUNS[0]} a {MELTING - RUNS[-1]} K")),
    (750, END, 7, verdict),
    (752, END, 7, lesson),
)  # fmt: skip

MOVING = (
    (0, SKETCH, sketch),
    (49, SKETCH, theory_curve),
    (269, FILM, clock),
    (290, FILM, count),
    (600, END, clock),
    (600, END, speeds),
)
LEAVES = 6  # frames


def paint(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    if shown := scene(frame):
        picture, seen = shown
        left, top, right, bottom = BOX
        box = page[top:bottom, left:right]
        box += seen * (picture - box)
    for start, stop, ramp, marks in CUES:
        if opacity := smooth(min((frame - start + 1) / ramp, (stop - frame) / LEAVES)):
            typeset.stamp(page, still(marks), opacity)
    for start, stop, marks in MOVING:
        opacity = smooth(min((frame - start + 1) / 5, (stop - frame) / LEAVES))
        if opacity and (moving := marks(frame)):
            typeset.stamp(page, typeset.layer(moving), opacity)
    page += (1 - smooth((LAST - frame) / 12)) * (canvas.PAPER - page)
    return np.rint(page).astype(np.uint8)


@lru_cache(maxsize=32)
def still(marks) -> np.ndarray:
    return typeset.layer(marks())


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("ice", reel, __doc__, SECONDS)

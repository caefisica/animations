"""The first scene of the nanotube reel: a graphene sheet that rolls into a tube."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from animations.canvas import PAPER
from animations.film import INK
from animations.lab_page import SOFT, arrow, caption, titled
from animations.marks import circle, faded, rule, smooth
from animations.tube_sim import BOND, RADIUS, SIDE, TURN
from animations.typeset import formula, level

ROLLED, ENDS = 191, 240  # frames
VIEW = (128, 263, 952, 951)  # left, top, right, bottom of the picture on the page
SCALE = 201  # px per nm
ORIGIN = np.array([298.0, 864.7])  # page px, where C and T start
RED, BLUE = "#C0504D", "#4A66A8"
CELLS = 10  # along the axis
MIDDLE = np.array([(CELLS - 0.5) / 2 * SIDE, 9.5 * BOND])  # of the sheet, nm
FINE = 3

STEP, RISE = 27.4, 23.75  # px, the chart of (n, m)
CORNER = np.array([337.0, 1538.0])
CHART_SIZE = 10


def bonds(rows: range, columns: range, closed: bool = False) -> np.ndarray:
    """Ends of the bonds in nm from the origin of C, T along x and C along y."""
    ends = []
    for row in rows:
        low = 1.5 * row * BOND
        for column in columns:
            x = (column + (row % 2) / 2) * SIDE
            top = (x, low + BOND)
            ends.append(((x, low), top))
            if row + 1 not in rows and not closed:
                continue
            for side in (-1, 1):
                beside = column + (row % 2) / 2 + side / 2
                if columns.start <= beside <= columns.stop - 0.5:
                    ends.append((top, (beside * SIDE, low + 1.5 * BOND)))
    return np.array(ends)


@lru_cache(maxsize=1)
def cut() -> tuple[np.ndarray, np.ndarray]:
    """The bonds of the piece that rolls, and which of them close the tube."""
    ends = bonds(range(2 * TURN), range(CELLS), closed=True)
    return ends, ends[:, 1, 1] > 1.5 * 2 * TURN * BOND - 0.25 * BOND


def bend(points: np.ndarray, frame: int) -> np.ndarray:
    """Page px of points of the sheet, and their depth in nm toward the viewer."""
    turned = smooth((frame - 97) / (ROLLED - 97))
    spin, tilt = 0.253 * turned, 1.3 * turned
    x, along = np.moveaxis(points - MIDDLE, -1, 0)
    curl = max(turned**1.1, 1e-4) / RADIUS
    y, z = np.sin(along * curl) / curl, (1 - np.cos(along * curl)) / curl
    x, y = (
        np.cos(spin) * x - np.sin(spin) * y,
        np.sin(spin) * x + np.cos(spin) * y,
    )
    middle = ORIGIN + SCALE * MIDDLE * (1, -1) + (0, 16.3 * turned**2.2)
    return np.stack(
        [
            middle[0] + SCALE * x,
            middle[1] - SCALE * (np.cos(tilt) * y - np.sin(tilt) * z),
            np.sin(tilt) * y + np.cos(tilt) * z,
        ],
        -1,
    )


def grey_level(value: float) -> tuple[int, int, int]:
    return (round(value),) * 3


def sheet(frame: int) -> np.ndarray:
    """The picture of the first scene."""
    size = (VIEW[2] - VIEW[0], VIEW[3] - VIEW[1])
    image = Image.new("RGB", (FINE * size[0], FINE * size[1]), tuple(map(int, PAPER)))
    pen = ImageDraw.Draw(image)

    def stroke(ends: np.ndarray, width: float, shade: float) -> None:
        a, b = FINE * (ends[:, :2] - VIEW[:2])
        pen.line([*a, *b], fill=grey_level(shade), width=round(FINE * width))

    paper = float(PAPER[0])
    pale = smooth((frame - 4) / 22) * (1 - smooth((frame - 72) / 19))
    if pale:
        everywhere = bonds(range(-2, 16), range(-4, 14))
        flat = ORIGIN + SCALE * everywhere * (1, -1)
        for ends in flat:
            stroke(ends, 1.6, paper - 56 * pale)
    if dark := smooth((frame - 73) / 9):
        ends, seam = cut()
        placed = bend(ends, frame)
        depth = placed[..., 2].mean(1)
        far = depth < np.median(depth[~seam])
        turned = smooth((frame - 97) / (ROLLED - 97))
        lost = smooth((frame - 98) / 12) * (150 + 60 * turned)
        closed = smooth((frame - ROLLED + 6) / 12)
        for i in np.argsort(depth):
            shade = 14 + (lost if far[i] else 0)
            seen = dark * (closed if seam[i] else 1)
            if seen:
                stroke(placed[i], 2.6, paper + seen * (shade - paper))
    return np.asarray(image.resize(size, Image.Resampling.BOX), float)


def vectors(frame: int) -> str:
    """a1, a2, C and T, until the sheet starts to roll."""
    marks = []
    if grown := smooth((frame - 32) / 20):
        for side, at in ((-1, (310, 878)), (1, (361, 797))):
            way = np.array([side / 2, -np.sqrt(3) / 2]) * SIDE * SCALE
            seen = faded(INK, grown)
            marks.append(arrow(ORIGIN, ORIGIN + 1.03 * grown * way, seen, 5, 18))
            name = "1" if side < 0 else "2"
            marks.append(
                level(at[1], 37, seen, f"$upright(bold(a))_bold({name})$", x=at[0])
            )
    if grown := smooth((frame - 65) / 27):
        for name, way, color, aside in (
            ("C", (0, 352 - ORIGIN[1]), RED, (-38.5, 12)),
            ("T", (482, 0), BLUE, (-14, 58)),
        ):
            tip = ORIGIN + grown * np.array(way)
            at = (ORIGIN + tip) / 2 + aside
            seen = faded(color, grown)
            marks.append(arrow(ORIGIN, tip, seen, 4.6, 19))
            marks.append(level(at[1], 37, seen, f"*{name}*", x=at[0]))
    return "".join(marks)


def place(n: float, m: float) -> np.ndarray:
    return CORNER + (STEP * (n + m / 2), -RISE * m)


def families() -> str:
    """The chart of the tubes (n, m), zigzag below and armchair above."""
    ends = [place(CHART_SIZE, 0), place(CHART_SIZE, CHART_SIZE)]
    marks = [rule(*CORNER, *end, "#CFCFCF", 1.6) for end in ends]
    for m in range(CHART_SIZE + 1):
        for n in range(m, CHART_SIZE + 1):
            style = 'fill: rgb("#FDFDFD"), stroke: 1.5pt + rgb("#8C8C8C")'
            marks.append(circle(place(n, m), 6.8, style))
    marks.append(level(1305, 30, SOFT, "*armchair*", x=762, align="left"))
    marks.append(level(1573, 30, SOFT, "*zigzag*", x=574))
    return "".join(marks)


def chosen(frame: int) -> str:
    tip = place(TURN, TURN)
    grown = smooth((frame - 65) / 27)
    marks = arrow(CORNER, CORNER + grown * (tip - CORNER), faded(RED, grown), 4.6, 19)
    if told := smooth((frame - 90) / 8):
        seen = faded(RED, told)
        marks += circle(tip, 8.5, f'fill: rgb("{seen}")')
        marks += level(1407, 35, seen, f"*({TURN},{TURN})*", x=598, align="left")
    return marks


def small(text: str) -> str:
    return level(1190, 30.5, "#333333", text)


def cues(title: str) -> list[tuple]:
    pair = f"({TURN},{TURN})"
    wide = "0,81"
    size = f'd = abs(bold("C"))/pi = a/pi sqrt(n^2 + n m + m^2) = "{wide} nm"'
    texts = [
        (1, ENDS, 10, titled(title, 40.8, 119)),
        (1, 95, 10, caption('grafeno · $bold(a)_"CC"$ = 0,142 nm')),
        (95, 193, 5, caption("se enrolla a lo largo de C")),
        (191, ENDS, 5, caption(f"{pair} · $bold(d)$ = |C|/$bold(pi)$ = {wide} nm")),
        (
            10,
            104,
            9,
            formula(
                1060,
                52,
                INK,
                'bold("C") = n thin upright(bold(a))_1 + m thin upright(bold(a))_2',
            )
            + small(f"$(n, m) = {pair}$: #h(0.4em) armchair"),
        ),
        (
            111,
            ENDS - 2,
            8,
            formula(1060, 43.8, INK, size)
            + small('$a = sqrt(3) thin a_"CC" = "0,246 nm"$'),
        ),
        (6, ENDS, 18, families()),
    ]
    return [(a, b, ramp, text.__str__) for a, b, ramp, text in texts]


MOVING = ((33, 108, vectors), (66, ENDS, chosen))

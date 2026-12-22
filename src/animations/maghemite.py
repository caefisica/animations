"""Render the maghemite reel: `python -m animations.maghemite [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from animations import canvas, film
from animations.canvas import Camera
from animations.film import INK
from animations.lab_page import (
    CHART,
    SOFT,
    Marks,
    Sheet,
    arrow,
    caption,
    compose,
    titled,
)
from animations.maghemite_sim import (
    CENTRE,
    CHAINS,
    CORNER,
    KELVINS,
    MEASURE,
    SETTLE,
    inside,
    window,
)
from animations.marks import circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 24
LAST = SECONDS * FPS - 1
DATA = Path("media/maghemite/maghemite.npz")
RED, BLUE = "#C25449", "#3E68AB"
ATOM_RED, ATOM_BLUE = "#A65F5E", "#586E95"
VIEW = (60, 200, 1020, 962)
MIDDLE = np.array([540, 605]) - VIEW[:2]
CAMERA = Camera(angle=np.radians(122), scale=1, centre=0, elevation=np.radians(20.2))

# Scenes are cut at these frames.
MOVES, HEATING, END = 287, 480, LAST + 100
CARD = 226
FIRST, RATE = 491.4, 7  # the frame of 0 K, and kelvins per frame


@lru_cache(maxsize=1)
def results() -> dict[str, np.ndarray]:
    with np.load(DATA) as data:
        return dict(data)


@lru_cache(maxsize=1)
def ordering() -> tuple[float, float]:
    """Where the susceptibility of each chain peaks: the mean and its spread.

    Three neighbouring temperatures are averaged first, against the noise.
    """
    answer = results()["answer"]
    soft = (answer[:-2] + answer[1:-1] + answer[2:]) / 3
    peaks = KELVINS[1 + soft.argmax(0)]
    return float(peaks.mean()), float(peaks.std(ddof=1))


def peak() -> str:
    middle, error = ordering()
    return f"T_C = {middle:.0f} plus.minus {error:.0f} thin upright(K)"


# The crystal, seen without perspective.


def scale(frame: int) -> float:
    """Pixels per cell: the camera backs off, then comes nearer the particle."""
    far = smooth((frame - 43) / 30)
    away = 1 / (1 / 314 + far * (1 / 95.5 - 1 / 314))
    return away * (1 + 0.392 * smooth((frame - 149) / 27))


def paint(color: str, seen: np.ndarray) -> list[tuple[int, int, int]]:
    ink = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    mixed = canvas.PAPER + np.asarray(seen)[:, None] * (ink - canvas.PAPER)
    return [tuple(row) for row in np.rint(mixed).astype(int).tolist()]


@lru_cache(maxsize=1)
def crystal() -> tuple[np.ndarray, ...]:
    """Sites from the middle, A or B, how far out each lies, and its first frame."""
    sites, tetrahedral = window()
    away = np.abs(sites - CENTRE)
    out = np.maximum(away.max(1), away.sum(1) / 1.5)
    out[inside(sites)] = 0
    first = np.full(len(sites), 70)
    # The nudge of `window` decides the faces here too.
    apart = np.abs(sites - CORNER - 2.5 - np.array([0.01, -0.01, -0.01])).max(1)
    first[apart < 1.5] = 60
    one = apart < 0.5
    first[one] = np.where(tetrahedral[one], 9, 21)
    return sites - CORNER - 2.5, tetrahedral, out, first


def depth(near: np.ndarray, reach: float) -> np.ndarray:
    """How much ink a mark keeps: the far side is paler."""
    return 0.8 + 0.2 * np.clip(near / reach, -1, 1)


def edges(sheet: Sheet, size: float, seen: float) -> None:
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    ends = MIDDLE + size * CAMERA.view(corners - 0.5)[:, :2] * (1, -1)
    ink = paint("#A9A9A9", np.array([seen]))[0]
    for i, a in enumerate(corners):
        for j, b in enumerate(corners):
            if i < j and np.abs(a - b).sum() == 1:
                sheet.stroke(ends[i], ends[j], 2, ink)


def atoms(frame: int) -> np.ndarray:
    sites, tetrahedral, out, first = crystal()
    # The cut moves inwards, from the corners of the cube to the particle.
    cut = 5.0 - 2.6 * (frame - 101) / 31
    seen = np.clip((frame - first + 1) / np.where(first < 60, 14, 16), 0, 1)
    seen = np.where(out > 0, seen * np.clip((cut - out) / 0.25 + 1, 0, 1), seen)
    shown = seen > 0
    size = scale(frame)
    right, up, near = CAMERA.view(sites[shown]).T
    places = MIDDLE + size * np.column_stack([right, -up])
    ink = seen[shown] * depth(near, 0.8 if frame < 60 else 2.8)
    kinds = tetrahedral[shown]
    colors = [
        a if kind else b
        for a, b, kind in zip(
            paint(ATOM_RED, ink), paint(ATOM_BLUE, ink), kinds, strict=True
        )
    ]
    sheet = Sheet(VIEW)
    if (cube := min((frame - 6) / 12, (56 - frame) / 9)) > 0:
        edges(sheet, size, min(cube, 1))
    radius = 4.6 * (size / 95.5) ** 0.75
    paper = tuple(int(c) for c in canvas.PAPER)
    for i in np.argsort(near):
        if ink[i] > 0.3:
            sheet.disc(places[i], radius + 1.6, paper)
        sheet.disc(places[i], radius, colors[i])
    return sheet.picture()


@lru_cache(maxsize=2)
def sticks(which: int, size: float, grown: float) -> np.ndarray:
    """The spins at one temperature, as arrows through their sites."""
    data = results()
    spins = data["spins"][which]
    return arrows(data["sites"], data["tetrahedral"], spins, size, grown)


def arrows(
    sites: np.ndarray,
    tetrahedral: np.ndarray,
    spins: np.ndarray,
    size: float,
    grown: float,
) -> np.ndarray:
    right, up, near = CAMERA.view(sites - CORNER - 2.5).T
    along = 0.185 * grown * CAMERA.view(spins)
    places = MIDDLE + size * np.column_stack([right, -up])
    half = size * along[:, :2] * (1, -1)
    front = np.clip(near / 4.8 + 0.5, 0, 1)
    ink = (0.55 + 0.45 * front) * (0.65 + 0.35 * grown)
    reds, blues = paint(ATOM_RED, ink), paint(ATOM_BLUE, ink)
    paper = tuple(int(c) for c in canvas.PAPER)
    thick = 1.5 + 1.4 * front
    dot = 5.8 * (1 - grown)
    sheet = Sheet(VIEW)
    for i in np.argsort(near):
        color = reds[i] if tetrahedral[i] else blues[i]
        tail, tip = places[i] - half[i], places[i] + half[i]
        sheet.stroke(tail, tip, thick[i] + 2.6, paper)
        sheet.stroke(tail, tip, thick[i], color)
        sheet.disc(tip, 0.75 * thick[i], color)
        if dot > 0.5:
            sheet.disc(places[i], dot, color)
    return sheet.picture()


def degree(frame: int) -> int:
    """The index of the temperature on show."""
    kelvin = np.clip(RATE * (frame - FIRST), 0, KELVINS[-1])
    return round(kelvin / KELVINS[1])


def picture(frame: int) -> tuple[np.ndarray, float] | None:
    if MOVES <= frame < HEATING:
        return None
    if frame < 163:
        return atoms(frame), 1
    grown = smooth((frame - 162) / 21)
    dim = 1 - 0.62 * smooth((frame - CARD) / 11) if frame < MOVES else 1
    return sticks(degree(frame), scale(frame), grown), dim


# Words and charts.


def spaced(*parts: str) -> str:
    return caption("#h(83pt)".join(parts))


def big(body: str, size: float = 47) -> str:
    return formula(1062, size, INK, body)


def small(body: str) -> str:
    return level(1189, 30.5, INK, body)


def counts() -> tuple[int, int]:
    kinds = results()["tetrahedral"]
    return int(kinds.sum()), int((~kinds).sum())


def title() -> str:
    a, b = counts()
    middle, error = ordering()
    return titled(
        f"$gamma$-Fe#sub[2]O#sub[3] de 4,0 nm: {a + b} espines dan "
        f"$T_C = {middle:.0f} plus.minus {error:.0f}$ K",
        39.8,
    )


def whole() -> str:
    a, b = counts()
    return formula(
        1062, 47, INK, f'm_0 = ({b} - {a}) / {a + b} = "{comma((b - a) / (a + b), 3)}"'
    ) + small(f"{3000 - a - b} de 3000 cationes cortados")


def bar(row: int, a: int, b: int, name: str) -> str:
    top, unit = 1319 + 86 * row, 549 / 3000
    marks = [
        curve(np.array([(start, top + 23.5), (stop, top + 23.5)]), color, 47)
        for start, stop, color in (
            (158, 158 + unit * a, RED),
            (158 + unit * a, 158 + unit * (a + b), BLUE),
        )
    ]
    total = level(top + 33, 37, INK, f"*{a + b}*", x=723, align="left")
    return (
        "".join(marks)
        + total
        + level(top + 73, 27, SOFT, f"*{name}*", x=723, align="left")
    )


def method() -> str:
    return level(561, 53, INK, "*MUESTREO MONTE CARLO*")


def after() -> str:
    text = "*Metrópolis #h(30pt) · #h(30pt) movimientos de Hinzke-Nowak*"
    return level(647, 34.5, SOFT, text)


def energy() -> str:
    pairs = "scripts(sum)_(i != j)"
    return big(
        f"cal(H) = -1/2 inline({pairs} J_(i j)) thin bold(S)_i dot bold(S)_j "
        "thick - thick k_u inline(limits(sum)_i) (bold(S)_i dot bold(e))^2",
        41,
    ) + small("$J_(A B) < 0, quad J_(B B) > 0, quad J_(A A) < 0$")


def attempt() -> str:
    return big("Delta E = cal(H)(bold(S)') - cal(H)(bold(S))", 43) + formula(
        1181, 37, INK, 'P = min(1, thick "e"^(-Delta E \\/ k_B T))'
    )


def averages() -> str:
    return big(
        "chevron.l m chevron.r = lr(| inline(sum_i) thin bold(S)_i |) thin \\/ N", 43
    ) + formula(
        1181,
        32,
        INK,
        "chi = (N mu_s) / (k_B T) (chevron.l m^2 chevron.r - chevron.l m chevron.r^2)",
    )


def chance(value: float) -> float:
    return 1571 - 246 * value


def step(value: float) -> float:
    return 398 + 107 * value


def chances() -> str:
    xs = [(step(v), f"*{'−' if v < 0 else ''}{abs(v)}*") for v in (-2, 0, 2, 4)]
    ys = [(chance(v), f"*{name}*") for v, name in ((0, "0"), (0.5, "0,5"), (1, "1"))]
    return film.axes(
        xs, ys, "$Delta E \\/ k_B T$", "$P$", (60, 1425), CHART, 30, 30, 38
    ) + curve(np.array([(398, 1282), (398, 1581)]), "#B9B9B9", 2, "(9pt, 7pt)")


def certain() -> str:
    name = level(1304, 31, SOFT, "*siempre*", x=180, align="left")
    return rule(161, chance(1), step(0), chance(1), INK, 3.6) + name


def unlikely() -> str:
    x = np.linspace(0, (CHART.right - 398) / 107, 80)
    line = curve(np.column_stack([step(x), chance(np.exp(-x))]), INK, 3.6)
    return line + formula(1448, 35, SOFT, 'bold("e"^(-Delta E \\/ k_B T))', x=730)


def move(x: float, name: str, turns: Sequence[float], cone: bool = False) -> str:
    """One circle of tried directions; the angles are from the vertical."""
    middle, radius = np.array([x, 573]), 119
    marks = [circle(middle, radius, 'stroke: 1.8pt + rgb("#BFBFBF")')]
    for turn in np.radians(turns):
        way = np.array([np.sin(turn), -np.cos(turn)])
        marks.append(
            curve(np.array([middle, middle + 107 * way]), "#A6A6A6", 1.8, "(9pt, 6pt)")
        )
        marks.append(arrow(middle + 104 * way, middle + 118 * way, "#A6A6A6", 1.8, 12))
    for turn in np.radians((-29, 29) if cone else ()):
        way = np.array([np.sin(turn), -np.cos(turn)])
        marks.append(rule(*middle, *(middle + 134 * way), "#BFBFBF", 1.8))
    marks.append(arrow(middle, middle - (0, 117), INK, 3.6, 14))
    return "".join(marks) + level(754, 35, SOFT, f"*{name}*", x=x)


def warm(kelvin):
    return 175 + 0.531 * np.asarray(kelvin, float)


def moment(value):
    return 1567 - 641 * np.asarray(value, float)


def heating() -> str:
    xs = [(float(warm(k)), f"*{k}*") for k in (0, 400, 800, 1200)]
    ys = [
        (float(moment(v)), f"*{name}*")
        for v, name in ((0, "0"), (0.2, "0,2"), (0.4, "0,4"))
    ]
    title_y = "$chevron.l bold(m) chevron.r$"
    return film.axes(xs, ys, "$T$ (K)", title_y, (46, 1428), CHART, 30, 30, 38)


def thousands(count: int) -> str:
    return f"{count:,}".replace(",", "#h(0.17em)")


def sampling() -> str:
    return level(1072, 41, INK, f"{len(KELVINS)} temperaturas × {CHAINS} cadenas") + (
        level(
            1189,
            28,
            INK,
            f"{thousands(SETTLE)} pasos de equilibrado + {thousands(MEASURE)} de medida",
        )
    )


def verdict() -> str:
    return big(peak(), 54) + small("canje calibrado a 950 K de volumen")


def kelvin(frame: int) -> str:
    return caption(f"$bold(T = {KELVINS[degree(frame)]})$ K")


def order(frame: int) -> str:
    until = degree(frame) + 1
    points = np.column_stack([warm(KELVINS), moment(results()["moment"].mean(1))])[
        :until
    ]
    line = curve(points, INK, 4) if until > 1 else ""
    return line + circle(points[-1], 8.4, f'fill: rgb("{INK}")')


def answers(frame: int) -> str:
    """The susceptibility, on a scale of its own."""
    answer = results()["answer"].mean(1)
    height = moment(0.35 * answer / answer.max())
    points = np.column_stack([warm(KELVINS), height])[: degree(frame) + 1]
    return curve(points, faded("#7F7F7F", smooth((frame - 552) / 36)), 1.9)


def answering() -> str:
    return level(1357, 31, SOFT, "*$bold(chi)$ (u. arb.)*", x=916)


def crossing() -> str:
    x = float(warm(ordering()[0]))
    line = curve(np.array([(x, 1276), (x, 1581)]), INK, 2.2, "(9pt, 6pt)")
    return line + formula(1301, 36, INK, "bold(T_C)", x=x - 36)


def cues(frame: int) -> list[tuple[int, int, int, Marks]]:
    """Stills as (start, stop, frames to come, marks), for the scene of `frame`."""
    a, b = counts()
    first = [
        (
            0,
            44,
            9,
            partial(
                spaced,
                "1 celda",
                "$bold(a) = $ 8,35 Å",
                '8 Fe$bold(""_A)$ + 16 Fe$bold(""_B)$',
            ),
        ),
        (43, 60, 2, partial(spaced, "1 celda", "24 cationes")),
        (59, 73, 2, partial(spaced, "3#super[3] celdas", "648 cationes")),
        (72, 100, 2, partial(spaced, "5#super[3] celdas", "3000 cationes")),
        (
            99,
            174,
            2,
            partial(
                spaced, "octaedro truncado", "$bold(D) =$ 4,0 nm", f"{a + b} cationes"
            ),
        ),
        (
            173,
            CARD,
            2,
            partial(
                spaced,
                f'{a} Fe$bold(""_A)$ arriba',
                f'{b} Fe$bold(""_B)$ abajo',
                f"$bold(m_0) =$ {comma((b - a) / (a + b), 3)}",
            ),
        ),
        (4, 97, 11, bulk),
        (104, CARD, 11, whole),
        (5, END, 15, partial(bar, 0, 8, 16, "1 celda")),
        (75, END, 14, partial(bar, 1, 1000, 2000, "5#super[3] celdas")),
        (132, END, 14, partial(bar, 2, a, b, "octaedro truncado")),
        (229, END, 13, method),
        (241, END, 16, after),
    ]
    second = [
        (0, END, 1, partial(caption, "movimientos de Hinzke-Nowak")),
        (0, END, 1, chances),
        (290, 359, 11, energy),
        (301, END, 15, partial(move, 269, "giro", (180,))),
        (311, END, 28, certain),
        (
            324,
            END,
            20,
            partial(move, 540, "uniforme", (-40, 40, 80, 120, 160, 200, 240, 280)),
        ),
        (348, END, 22, partial(move, 811, "angular", (-22, -11, 11, 22), True)),
        (351, END, 36, unlikely),
        (364, 420, 11, attempt),
        (420, 479, 11, averages),
    ]
    third = [
        (0, END, 1, heating),
        (484, 582, 11, sampling),
        (553, END, 36, answering),
        (588, END, 12, verdict),
        (int(FIRST + ordering()[0] / RATE), END, 8, crossing),
    ]
    scene = first if frame < MOVES else second if frame < HEATING else third
    return [(0, END, 9, title), *scene]


def bulk() -> str:
    return big("m_0 = (N_B - N_A) / (N_A + N_B)") + formula(
        1181, 31, INK, '"en volumen:" (16 - 8) / 24 = 1/3'
    )


def moving(frame: int) -> list:
    if frame < HEATING:
        return []
    shown = [(0, END, kelvin), (0, END, order)]
    return shown if frame < 553 else [(0, END, answers), *shown]


def page(frame: int) -> np.ndarray:
    return compose(frame, LAST, picture(frame), VIEW, cues(frame), moving(frame))


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [page(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("maghemite", reel, __doc__, SECONDS)

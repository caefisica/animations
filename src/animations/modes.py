"""One loop carries the first mode of phospholipase A2: principal components."""

from collections.abc import Iterator, Sequence

import numpy as np
from PIL import Image

from animations import film, typeset
from animations import modes_data as data
from animations.c2 import EDGE, GREY, INK, PANEL, PAPER, drawn, lay, sans, seen
from animations.film import vertical
from animations.marks import area, curve, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 540
SHOTS_AT = 72, 250  # corner of the page of the pictures
SLAB_COLOR = "#A1AEBA"
SLAB = np.array(
    [[72, 800], [700, 823], [808, 835], [1008, 902], [1008, 1000], [72, 1000]]
)
RED, GOLD, PALE, PURPLE, BLUE = "#CF6A46", "#DDA63C", "#B9B0A4", "#865EA6", "#3D78B8"
LEFT, RIGHT, TOP, BASE = 142.5, 937, 1220, 1620
SHOWN = 40  # modes in the chart
BINS = np.linspace(-130, 130, 53)  # Å
Q_SPAN = -130, 130


def loop() -> np.ndarray:
    residues = data.saved().residues
    return (residues >= data.LOOP[0]) & (residues <= data.LOOP[1])


def share(count: int) -> float:
    """Percent of the variance in the first modes."""
    sizes = data.saved().sizes
    return 100 * sizes[:count].sum() / sizes.sum()


def up(value: np.ndarray, high: float) -> np.ndarray:
    return BASE - (BASE - TOP) * np.asarray(value) / high


def across(value: np.ndarray, low: float, high: float) -> np.ndarray:
    return LEFT + (RIGHT - LEFT) * (np.asarray(value) - low) / (high - low)


def by_residue(value: np.ndarray) -> np.ndarray:
    residues = data.saved().residues
    return across(value, residues[0], residues[-1])


def floor(places: Sequence[tuple[float, str]], name: str) -> str:
    """The panel, both axes and the marks along the bottom."""
    width, height = RIGHT - LEFT, BASE - TOP
    fill = f'rect(width: {width}pt, height: {height}pt, fill: rgb("{PANEL}"))'
    marks = [
        f"#place(top + left, dx: {LEFT}pt, dy: {TOP}pt, {fill})\n",
        rule(LEFT, TOP, LEFT, BASE, INK, 2),
        rule(LEFT, BASE, RIGHT, BASE, INK, 2),
    ]
    for x, text in places:
        marks += [
            rule(x, BASE, x, BASE + 9, INK, 2),
            level(BASE + 35, 28, INK, text, x),
        ]
    return "".join([*marks, level(BASE + 69, 32, INK, name, 540)])


def side(high: float, values: Sequence[float], name: str) -> str:
    marks = []
    for value in values:
        y = float(up(value, high))
        marks += [
            rule(LEFT - 9, y, LEFT, y, INK, 2),
            level(y + 9.5, 28, INK, comma(value, 0), LEFT - 14, "right"),
        ]
    return "".join([*marks, vertical((66, (TOP + BASE) / 2), 32, name)])


def residue_floor() -> str:
    return floor(
        [(float(by_residue(n)), f"{n}") for n in range(100, 701, 100)], "residuo"
    )


def weight_axes() -> str:
    return residue_floor() + side(6.5, range(7), "peso en el modo 1 (%)")


def mode_places() -> np.ndarray:
    return across(np.arange(1, SHOWN + 1), 0, SHOWN + 1)


def mode_axes() -> str:
    xs = mode_places()
    ticks = [(float(xs[n - 1]), f"{n}") for n in (1, 10, 20, 30, 40)]
    return floor(ticks, "modo") + side(3400, range(0, 3001, 1000), "")


def along_axes() -> str:
    ticks = [(float(across(q, *Q_SPAN)), comma(q, 0)) for q in range(-100, 101, 50)]
    return floor(ticks, "_q_#sub[1] (Å)") + vertical(
        (100, (TOP + BASE) / 2), 32, "cuadros"
    )


def title() -> str:
    return (
        level(124, 66, INK, "Un solo lazo lleva el modo 1", 72, "left")
        + rule(72, 170, 1008, 170, EDGE, 2)
        + level(225, 35, GREY, "ordenado por _q_#sub[1], no por el tiempo", 72, "left")
    )


def credit() -> str:
    return level(
        1760, 27, GREY, "Datos: Braza, Dennis y Amaro (2025), J. Phys. Chem. Lett."
    ) + level(
        1800, 27, GREY, "cPLA#sub[2], 15 simulaciones de 500 ns en cinco condiciones"
    )


def covariance() -> str:
    left, right = (
        f'(bold("r")_{at} - chevron.l bold("r")_{at} chevron.r)' for at in "ij"
    )
    return level(1110, 46, INK, f"$C_(i j) = chevron.l {left} dot {right} chevron.r$")


def problem() -> str:
    count = 3 * len(data.saved().residues)
    return level(1085, 52, INK, '$C bold("v")_a = lambda_a bold("v")_a$') + level(
        1147, 32, INK, f"3#emph[N] = {count} grados de libertad"
    )


def first() -> str:
    return level(1110, 48, INK, f"modo 1: {comma(share(1), 1)} % de la varianza")


def carried() -> str:
    held = loop()
    weight = 100 * data.saved().weight[held].sum()
    return level(
        1085, 48, INK, f"_w_#sub[1]#[(lazo 495–540)] = {comma(weight, 1)} %"
    ) + level(1147, 32, INK, f"en {held.sum()} de {len(held)} residuos")


def few() -> str:
    half, most = (data.needed(data.saved().sizes, part) for part in (0.5, 0.9))
    return level(1110, 48, INK, f"{half} modos → 50 % #h(1.2em) {most} → 90 %")


def flat() -> str:
    value = comma(data.excess(data.saved().along), 2)
    return level(1085, 52, INK, f"$gamma_2$(_q_#sub[1]) = {value}") + level(
        1147, 32, INK, "no es un modo, es una transición"
    )


def swing(page: np.ndarray, frame: int) -> None:
    """The RMSF, drawn part by part while its scale grows with it."""
    stop = 184
    if not (opacity := seen(frame, 0, stop)):
        return
    saved = data.saved()
    part = min(max((frame - 14) / 126, 0), 1)
    # The scale opens ahead of the tallest point drawn, never in a jump.
    ahead = np.maximum.accumulate(saved.rmsf)
    reach = np.arange(len(ahead)) / (len(ahead) - 1)
    near = np.exp(-(((reach - part - 0.03) / 0.025) ** 2))
    high = max(6, 1.15 * float((near * ahead).sum() / near.sum()))
    step = 2 if high < 12 else 5
    marks = residue_floor() + side(high, range(0, int(high) + 1, step), "RMSF (Å)")
    marks += level(
        TOP + 34, 30, GREY, f"los {len(ahead)} carbonos $alpha$", LEFT + 14, "left"
    )
    if part:
        line = np.stack([by_residue(saved.residues), up(saved.rmsf, high)], -1)
        marks += curve(drawn(line, part), BLUE, 2.6)
    typeset.stamp(page, typeset.layer(sans(marks)), opacity)


def weights(page: np.ndarray, frame: int) -> None:
    start, stop = 178, 270
    lay(page, weight_axes, frame, start, stop)
    rise = smooth((frame - start - 6) / 26)
    if rise and (opacity := seen(frame, start, stop)):
        saved = data.saved()
        xs = by_residue(saved.residues)
        line = np.stack([xs, up(100 * saved.weight * rise, 6.5)], -1)
        shape = np.concatenate([[[xs[0], BASE]], line, [[xs[-1], BASE]]])
        marks = area(shape, f"{RED}55") + curve(line, RED, 2.6)
        typeset.stamp(page, typeset.layer(marks), opacity)
    lay(page, loop_name, frame, 206, stop)


def loop_name() -> str:
    y, x = TOP + 90, float(by_residue(data.LOOP[1])) + 6
    return (
        level(y + 10, 30, GREY, "lazo 495–540", x + 60, "left")
        + rule(x, y, x + 50, y, GREY, 2)
        + curve(np.array([[x + 11, y - 7], [x, y], [x + 11, y + 7]]), GREY, 2)
    )


def bar(page: np.ndarray, left: float, right: float, top: float, color: str) -> None:
    paint = [int(color[at : at + 2], 16) for at in (1, 3, 5)]
    page[round(top) : BASE, round(left) : round(right)] = paint


def sizes(page: np.ndarray, frame: int) -> None:
    start, stop = 264, 466
    if not (opacity := seen(frame, start, stop)):
        return
    under = page.copy()
    lay(page, mode_axes, frame, -100)
    values = data.saved().sizes[:SHOWN]
    for index, (x, value) in enumerate(zip(mode_places(), values, strict=True)):
        rise = smooth((frame - start - 4 - index) / 26)
        color = RED if index == 0 else GOLD if index < 4 else PALE
        bar(page, x - 7, x + 7, float(up(value * rise, 3400)), color)
    lay(page, size_name, frame, -100)
    lay(page, first_name, frame, 292)
    page[:] = under + opacity * (page - under)


def size_name() -> str:
    return level(TOP + 44, 32, INK, "$lambda_a$ (Å#super[2])", RIGHT - 14, "right")


def first_name() -> str:
    x, y = float(mode_places()[0]), float(up(data.saved().sizes[0], 3400))
    return level(y + 24, 32, RED, f"{comma(share(1), 1)} %", x + 18, "left")


def counts() -> tuple[np.ndarray, np.ndarray]:
    found, _ = np.histogram(data.saved().along, BINS)
    return (BINS[1:] + BINS[:-1]) / 2, found


def bell() -> str:
    """The Gaussian of the same mean and spread."""
    along = data.saved().along
    q = np.linspace(*Q_SPAN, 200)
    spread = along.std()
    high = np.exp(-(((q - along.mean()) / spread) ** 2) / 2)
    high *= along.size * (BINS[1] - BINS[0]) / spread / np.sqrt(2 * np.pi)
    line = np.stack([across(q, *Q_SPAN), up(high, 1.12 * counts()[1].max())], -1)
    return curve(line, RED, 2.6, "(11pt, 7pt)") + level(
        TOP + 44, 30, RED, "gaussiana", LEFT + 24, "left"
    )


def spread_of(page: np.ndarray, frame: int) -> None:
    start = 458
    lay(page, along_axes, frame, start)
    if rise := smooth((frame - start - 4) / 24):
        middles, found = counts()
        line = np.stack(
            [across(middles, *Q_SPAN), up(found * rise, 1.12 * found.max())], -1
        )
        shape = np.concatenate([[[line[0, 0], BASE]], line, [[line[-1, 0], BASE]]])
        marks = area(shape, f"{PURPLE}44") + curve(line, PURPLE, 2.8)
        typeset.stamp(page, typeset.layer(marks), seen(frame, start))
    lay(page, bell, frame, 486)


def picture(page: np.ndarray, frame: int) -> None:
    typeset.stamp(page, typeset.layer(area(SLAB, SLAB_COLOR)))
    with Image.open(data.SHOTS / "chain" / f"{frame:04d}.png") as image:
        shot = np.asarray(image.convert("RGBA"))
    left, top = SHOTS_AT
    height, width = shot.shape[:2]
    typeset.stamp(page[top : top + height, left : left + width], shot)


def place(frame: int) -> str:
    passed = data.saved().passed
    at = frame / (FRAMES - 1) * (len(passed) - 1)
    value = float(np.interp(at, range(len(passed)), passed))
    return level(225, 35, GREY, f"_q_#sub[1] = {value:+.0f} Å", 1008, "right")


def paint(frame: int) -> np.ndarray:
    paper = np.array([int(PAPER[at : at + 2], 16) for at in (1, 3, 5)], float)
    page = np.tile(paper, (1920, 1080, 1))
    lay(page, title, frame, -100)
    lay(page, credit, frame, -100)
    typeset.stamp(page, typeset.layer(sans(place(frame))))
    picture(page, frame)
    for chart in (swing, weights, sizes, spread_of):
        chart(page, frame)
    for marks, start, stop in (
        (covariance, 8, 98),
        (problem, 98, 194),
        (first, 194, 298),
        (carried, 298, 388),
        (few, 388, 474),
        (flat, 474, np.inf),
    ):
        lay(page, marks, frame, start, stop)
    veil = max(1 - (frame + 3) / 12, (frame - FRAMES + 11) / 10)
    page += smooth(veil) * (paper - page)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("modes", reel, __doc__, FRAMES / FPS)

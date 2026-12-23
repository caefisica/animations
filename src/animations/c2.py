"""Calcium steadies the C2 domain of phospholipase A2: five conditions compared."""

from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from animations import c2_data as data
from animations import film, typeset
from animations.film import vertical
from animations.marks import area, curve, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 540
SPAN = 500  # ns
SWAP, FADE = 360, 12  # the frame where the tubes come, and how long it takes
SHOTS_AT = 90, 250  # corner of the page of the pictures
PAPER, PANEL, EDGE = "#FAF5EF", "#F0EBE0", "#DDD5C6"
INK, GREY = "#221E1B", "#857A6E"
COLORS = "#3D78B8", "#409674", "#DDA63C", "#865EA6", "#CF6A46"
NAMES = "agua", "membrana", "+Ca", "+PIP#sub[2]", "+Ca+PIP#sub[2]"
LEFT, RIGHT, TOP, BASE = 142.5, 937, 941, 1556
HIGH = 9, 4.6, 3  # tops of the scales of the three charts
BARS = 225 + 157 * np.arange(5)
WIDE = 94

Marks = Callable[[], str]


def sans(body: str) -> str:
    return (
        '#[#set text(font: "New Computer Modern Sans", weight: "bold")\n'
        '#show math.equation: set text(weight: "bold")\n'
        f"{body}]\n"
    )


@lru_cache(maxsize=64)
def ink(marks: Marks) -> np.ndarray:
    return typeset.layer(sans(marks()))


def seen(frame: float, start: float, stop: float = np.inf) -> float:
    return smooth(min((frame - start) / FADE, (stop - frame) / FADE))


def lay(
    page: np.ndarray, marks: Marks, frame: float, start: float, stop: float = np.inf
) -> None:
    if opacity := seen(frame, start, stop):
        typeset.stamp(page, ink(marks), opacity)


def up(value: np.ndarray, high: float) -> np.ndarray:
    return BASE - (BASE - TOP) * np.asarray(value) / high


def across(residue: np.ndarray) -> np.ndarray:
    return np.interp(residue, data.C2, (LEFT, RIGHT))


def panel() -> str:
    width, height = RIGHT - LEFT, BASE - TOP
    fill = f'rect(width: {width}pt, height: {height}pt, fill: rgb("{PANEL}"))'
    return f"#place(top + left, dx: {LEFT}pt, dy: {TOP}pt, {fill})\n"


def frame_(high: float, values: Sequence[float], digits: int, name: str) -> str:
    marks = [rule(LEFT, TOP, LEFT, BASE, INK, 2), rule(LEFT, BASE, RIGHT, BASE, INK, 2)]
    for value in values:
        y = float(up(value, high))
        marks += [
            rule(LEFT - 9, y, LEFT, y, INK, 2),
            level(y + 9.5, 28, INK, comma(value, digits), LEFT - 14, "right"),
        ]
    return "".join(
        [*marks, vertical((92 if digits == 0 else 72, (TOP + BASE) / 2), 34, name)]
    )


def profile_axes() -> str:
    marks = [panel(), frame_(HIGH[0], range(10), 0, "RMSF (Å)")]
    for residue in range(20, 121, 20):
        x = float(across(residue))
        marks += [
            rule(x, BASE, x, BASE + 9, INK, 2),
            level(BASE + 35, 28, INK, f"{residue}", x),
        ]
    return "".join([*marks, level(BASE + 69, 32, INK, "residuo", 540)])


def bar_axes(high: float, values: Sequence[float], digits: int, name: str) -> str:
    marks = [panel(), frame_(high, values, digits, name)]
    for index, x in enumerate(BARS):
        marks += [
            rule(x, BASE, x, BASE + 9, INK, 2),
            level(BASE + 36, 28, INK, f"C{index + 1}", x),
            level(BASE + 68, 23, COLORS[index], NAMES[index], x),
        ]
    return "".join(marks)


def size_axes() -> str:
    return bar_axes(HIGH[1], range(5), 0, "RMSF (Å)")


def error_axes() -> str:
    return bar_axes(HIGH[2], np.arange(7) / 2, 1, "$sigma$ contra el agua")


def title() -> str:
    return level(
        124, 53, INK, "Estabilización del dominio C2 por Ca#super[2+]", 72, "left"
    ) + rule(72, 170, 1008, 170, EDGE, 2)


def definition() -> str:
    return level(
        760,
        52,
        INK,
        'RMSF#sub[_i_] $= sqrt(chevron.l |bold("r")_i - chevron.l bold("r")_i '
        "chevron.r|^2 chevron.r)$",
    )


def about() -> str:
    first, last = data.C2
    return level(710, 48, INK, f"dominio C2 = residuos {first}–{last}") + level(
        777, 31, INK, "sándwich $beta$ de ocho hebras"
    )


def runs() -> np.ndarray:
    """RMSF of the domain against the protein: condition, run."""
    return data.overall(data.domain().swing)


def own() -> np.ndarray:
    return data.overall(data.domain().inner).mean(1)


def compared() -> str:
    size = runs().mean(1)
    return level(755, 42, COLORS[0], f"agua {comma(size[0], 2)} Å", 322) + level(
        755, 42, COLORS[4], f"+Ca+PIP#sub[2] {comma(size[4], 2)} Å", 720
    )


def change() -> str:
    size = runs().mean(1)
    percent = comma(100 * (size[4] / size[0] - 1), 0)
    return level(727, 55, INK, f"{percent} % de fluctuación") + level(
        790, 31, INK, "el dominio se mece menos contra el resto de la proteína"
    )


def thicker() -> str:
    first, last = own()[[0, 4]]
    return level(727, 43, INK, "el tubo engorda con el RMSF") + level(
        790,
        31,
        INK,
        f"dentro del propio dominio cambia poco: {comma(first, 2)} y {comma(last, 2)} Å",
    )


def edge() -> str:
    sigma = comma(data.apart(runs())[4], 1)
    return level(715, 52, INK, f"{sigma} $sigma$ con tres réplicas") + level(
        790, 34, INK, "justo en el filo"
    )


def credit() -> str:
    return level(
        1760, 27, GREY, "Datos: Braza, Dennis y Amaro (2025), J. Phys. Chem. Lett."
    ) + level(1800, 27, GREY, "cPLA#sub[2], media de tres réplicas de 500 ns")


def water_name() -> str:
    return level(983, 33, COLORS[0], NAMES[0], 154, "left")


def bound_name() -> str:
    return level(1028, 33, COLORS[4], NAMES[4], 154, "left")


def lines() -> np.ndarray:
    """The two profiles on the page: water, and calcium with PIP2."""
    swing = data.domain().swing.mean(1)
    xs = across(data.RESIDUES)
    return np.stack([np.stack([xs, up(swing[index], HIGH[0])], -1) for index in (0, 4)])


def drawn(line: np.ndarray, share: float) -> np.ndarray:
    """The first part of a line, its end between two points."""
    at = min(max(share, 0), 1) * (len(line) - 1)
    whole = int(at)
    tip = [np.interp(at, range(len(line)), axis) for axis in line.T]
    return np.concatenate([line[: whole + 1], [tip]])


def profiles(page: np.ndarray, frame: int) -> None:
    stop = 254
    lay(page, profile_axes, frame, 0, stop)
    lay(page, water_name, frame, 6, stop)
    lay(page, bound_name, frame, 170, stop)
    water, bound = lines()
    first, second = (frame - 25) / 109, (frame - 164) / 36
    marks = ""
    if second > 0:
        low = drawn(bound, second)
        high = drawn(water, second)
        gap = np.concatenate([high, low[::-1]])
        marks += area(gap, f"{COLORS[0]}2E")
    if first > 0:
        marks += curve(drawn(water, first), COLORS[0], 2.6)
    if second > 0:
        marks += curve(low, COLORS[4], 2.6)
    if marks:
        typeset.stamp(page, typeset.layer(marks), seen(frame, -FADE, stop))


def bars(
    page: np.ndarray, frame: int, values: np.ndarray, high: float, start: float
) -> None:
    """Bars that rise one after another."""
    left, right = np.rint(BARS - WIDE / 2), np.rint(BARS + WIDE / 2)
    for index, value in enumerate(values):
        rise = smooth((frame - start - 4 * index) / 26)
        top = round(float(up(value * rise, high)))
        color = [int(COLORS[index][at : at + 2], 16) for at in (1, 3, 5)]
        page[top:BASE, int(left[index]) : int(right[index])] = color


def whiskers(values: np.ndarray, spread: np.ndarray) -> str:
    marks = []
    for x, value, error in zip(BARS, values, spread, strict=True):
        low, high = up(value - error, HIGH[1]), up(value + error, HIGH[1])
        marks += [
            rule(x, low, x, high, INK, 2),
            *(rule(x - 9, y, x + 9, y, INK, 2) for y in (low, high)),
        ]
    return "".join(marks)


def errors() -> str:
    return whiskers(runs().mean(1), runs().std(1, ddof=1))


def named(texts: dict[int, str], heights: np.ndarray, high: float) -> str:
    """Values over some bars, above their whiskers."""
    return "".join(
        level(float(up(heights[at], high)) - 14, 31, COLORS[at], text, BARS[at])
        for at, text in texts.items()
    )


def size_names() -> str:
    size, spread = runs().mean(1), runs().std(1, ddof=1)
    texts = {at: f"{comma(size[at], 2)} Å" for at in (0, 4)}
    return named(texts, size + spread, HIGH[1])


def error_name() -> str:
    sigma = data.apart(runs())
    return named({4: f"{comma(sigma[4], 1)} $sigma$"}, sigma, HIGH[2])


def limit() -> str:
    y = float(up(2, HIGH[2]))
    return curve(np.array([[LEFT, y], [RIGHT, y]]), INK, 2.2, "(11pt, 7pt)")


def sizes(page: np.ndarray, frame: int) -> None:
    start, stop = 244, 452
    share = seen(frame, start, stop)
    if not share:
        return
    under = page.copy()
    lay(page, size_axes, frame, -FADE)
    bars(page, frame, runs().mean(1), HIGH[1], start + 4)
    lay(page, errors, frame, 284)
    lay(page, size_names, frame, 292)
    page[:] = under + share * (page - under)


def distances(page: np.ndarray, frame: int) -> None:
    start = 440
    share = seen(frame, start)
    if not share:
        return
    under = page.copy()
    lay(page, error_axes, frame, -FADE)
    bars(page, frame, data.apart(runs()), HIGH[2], start + 6)
    lay(page, limit, frame, 454)
    lay(page, error_name, frame, 474)
    page[:] = under + share * (page - under)


def picture(page: np.ndarray, name: str, frame: int, opacity: float) -> None:
    if not opacity:
        return
    with Image.open(data.SHOTS / name / f"{frame:04d}.png") as image:
        shot = np.asarray(image.convert("RGBA"))
    left, top = SHOTS_AT
    height, width = shot.shape[:2]
    typeset.stamp(page[top : top + height, left : left + width], shot, opacity)


def clock(frame: int) -> str:
    time = min(SPAN * frame // (FRAMES - 1), SPAN - 1)
    return level(225, 35, GREY, f"_t_ = {time} ns", 1008, "right")


def paint(frame: int) -> np.ndarray:
    paper = np.array([int(PAPER[at : at + 2], 16) for at in (1, 3, 5)], float)
    page = np.tile(paper, (1920, 1080, 1))
    lay(page, title, frame, -FADE)
    lay(page, credit, frame, -FADE)
    typeset.stamp(page, typeset.layer(sans(clock(frame))))
    tubes = smooth((frame - SWAP) / FADE)
    if tubes < 1:
        picture(page, "snapshots", frame, 0.88 * (1 - tubes))
    picture(page, "tubes", frame, tubes)
    profiles(page, frame)
    sizes(page, frame)
    distances(page, frame)
    for marks, start, stop in (
        (definition, 6, 80),
        (about, 82, 174),
        (compared, 176, 278),
        (change, 278, 360),
        (thicker, 360, 450),
        (edge, 450, np.inf),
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
    film.command("c2", reel, __doc__, FRAMES / FPS)

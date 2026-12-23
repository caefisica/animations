"""Render the unfolding protein reel: `python -m animations.trpcage [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from animations import film, typeset
from animations import trpcage_data as data
from animations.marks import area, curve, rule, smooth
from animations.palette import comma
from animations.trpcage_data import BOX, COLORS, FRAMES, KINDS
from animations.trpcage_sim import COLD, END, FRAME, HOT, JUMP
from animations.typeset import formula, level
from animations.video import FPS, paint_all

PAPER, PANEL = np.array([242, 224, 199.0]), "#E9D9BC"
INK, GREY, EDGE = "#1E140A", "#7D6F5C", "#8B7A5D"
RED, BLUE = COLORS[0], COLORS[2]
GREEN, PURPLE, OLIVE = "#1C6B45", "#57297D", "#8C7429"
LEFT, RIGHT = 82, 863
HEAT, COOL, WARM = (1032, 1095), (1104, 1207), (1216, 1319)  # top and base
LOW = 1365, 1537
SMALL = {"rmsd": (82, 435), "bonds": (509, 863)}
FADE = 12  # frames
SPLIT = round(JUMP / END * (FRAMES - 1))  # frame of the jump
END_TABLE = 806


def sans(body: str) -> str:
    return f'#[#set text(font: "DejaVu Sans")\n{body}]\n'


def seen(frame: float, start: float, stop: float = np.inf) -> float:
    return smooth(min((frame - start) / FADE, (stop - frame) / FADE))


def across(time, box=(LEFT, RIGHT)):
    return box[0] + np.asarray(time) / END * (box[1] - box[0])


def panel(left: float, top: float, right: float, base: float) -> str:
    corners = np.array([(left, top), (right, top), (right, base), (left, base)])
    axes = [
        rule(left, top, left, base, EDGE, 2),
        rule(left, base, right, base, EDGE, 2),
    ]
    return area(corners, PANEL) + "".join(axes)


def side(y: float, x: float, text: str, lower: float = 0) -> str:
    tick = rule(x - 6, y, x, y, INK, 1.6)
    return tick + level(y + 7 + lower, 19, INK, text, x - 9, "right")


def foot(base: float, box: tuple, times: Sequence[int], named: bool = True) -> str:
    marks = [rule(x, base, x, base + 6, INK, 1.6) for x in across(times, box)]
    if named:
        marks += [
            level(base + 27, 19, INK, str(time), float(across(time, box)))
            for time in times
        ]
    return "".join(marks)


# Heights on the page.


def warmth(kelvin):
    return np.interp(kelvin, (COLD, HOT), (1083.5, 1046))


def row(residue, box: tuple):
    return box[1] - (np.asarray(residue) - 0.5) / 20 * (box[1] - box[0])


def low(name: str, value):
    return LOW[1] - np.asarray(value) * {"rmsd": 14.58, "bonds": 11.8}[name]


def upright(x: float, y: float, text: str) -> str:
    return film.vertical((x, y), 22, text)


@lru_cache(maxsize=1)
def furniture() -> np.ndarray:
    """All that stays on the page from the first frame to the last."""
    middle = "#h(9pt)·#h(9pt)"
    parts = "Trp-cage", "PDB 1L2Y modelo 1", "AMBER99SB-ILDN / TIP3P", "GROMACS 2026.3"
    marks = [
        level(160, 43.4, INK, "*Desplegamiento térmico de una proteína*"),
        level(196, 25.4, GREY, middle.join(parts)),
        level(245, 46.6, BLUE, f"*{COLD} K*", 112, "left"),
        level(245, 23.5, GREY, "el control", 277, "left"),
        panel(LEFT, HEAT[0], RIGHT, HEAT[1]),
        foot(HEAT[1], (LEFT, RIGHT), range(0, 17, 2), False),
        upright(18, sum(HEAT) / 2, "T (K)"),
        *(side(float(warmth(kelvin)), LEFT, str(kelvin)) for kelvin in (COLD, HOT)),
        upright(24, 1213, "residuo"),
    ]
    for box, last in ((COOL, False), (WARM, True)):
        marks += [
            panel(LEFT, box[0], RIGHT, box[1]),
            foot(box[1], (LEFT, RIGHT), range(0, 17, 2), last),
            *(
                side(float(row(residue, box)), LEFT, str(residue), lower)
                for residue, lower in ((1, -5), (10, 0), (20, 6))
            ),
        ]
    for index, (name, color) in enumerate(zip(KINDS, COLORS, strict=True)):
        base = 1130 + 38.9 * index
        square = np.array(
            [(884, base - 20), (907, base - 20), (907, base + 3), (884, base + 3)]
        )
        marks += [area(square, color), level(base, 24, INK, name, 912, "left")]
    for name, title, ticks, x in (
        ("rmsd", "RMSD (Å)", (0, 5, 10), 24),
        ("bonds", "H-bond", (0, 5, 10), 452),
    ):
        box = SMALL[name]
        marks += [
            panel(box[0], LOW[0], box[1], LOW[1]),
            foot(LOW[1], box, (0, 5, 10, 15)),
            level(1593, 22, INK, "t (ns)", sum(box) / 2),
            upright(x, sum(LOW) / 2, title),
            *(side(float(low(name, tick)), box[0], str(tick)) for tick in ticks),
        ]
    return typeset.layer(sans("".join(marks)))


@lru_cache(maxsize=1)
def names() -> np.ndarray:
    """The names of the runs, over the data."""
    marks = []
    for (top, _), kelvin, color in ((COOL, COLD, BLUE), (WARM, HOT, RED)):
        patch = np.array([(84, top), (172, top), (172, top + 27), (84, top + 27)])
        marks += [
            area(patch, PANEL),
            level(top + 23, 21, color, f"*{kelvin} K*", 91, "left"),
        ]
    for left, _ in SMALL.values():
        marks += [
            level(1389, 20, BLUE, f"*{COLD} K*", left + 11, "left"),
            level(1412, 20, RED, f"*{HOT} K*", left + 11, "left"),
        ]
    return typeset.layer(sans("".join(marks)))


@lru_cache(maxsize=1)
def record() -> np.ndarray:
    """Every line of the charts, whole. The page uncovers it from the left."""
    runs, marks = data.runs(), []
    times = np.arange(len(runs["cold"].rmsd)) * FRAME / 1000
    for name, color in (("hot", RED), ("cold", BLUE)):
        run = runs[name]
        since = times >= (JUMP if name == "hot" else 0)
        few = np.flatnonzero(since)[::4]
        marks.append(
            curve(np.column_stack([across(times), warmth(run.heat)])[few], color, 2)
        )
        marks.append(
            curve(
                np.column_stack(
                    [across(times, SMALL["bonds"]), low("bonds", run.bonds)]
                )[since],
                color,
                1.6,
            )
        )
    for name, color in (("cold", BLUE), ("hot", RED)):
        since = times >= (JUMP if name == "hot" else 0)
        path = [across(times, SMALL["rmsd"]), low("rmsd", runs[name].rmsd)]
        marks.append(curve(np.column_stack(path)[since][::2], color, 2))
    return typeset.layer("".join(marks))


@lru_cache(maxsize=1)
def strips() -> np.ndarray:
    """The fold of every residue, a column of pixels per moment."""
    ink = np.zeros((1920, 1080, 4), np.uint8)
    colors = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in COLORS])
    for (top, base), run in zip((COOL, WARM), data.runs().values(), strict=True):
        columns = (
            np.linspace(0, len(run.kinds) - 1, RIGHT - LEFT - 2).round().astype(int)
        )
        rows = np.arange(base - top - 1) * 20 // (base - top - 1)
        ink[top : base - 1, LEFT + 2 : RIGHT, :3] = colors[
            run.kinds[columns][:, 19 - rows].T
        ]
        ink[top : base - 1, LEFT + 2 : RIGHT, 3] = 255
    return ink


@lru_cache(maxsize=1)
def jump() -> np.ndarray:
    """The dashed line at the jump, on every chart."""
    spots = [(float(across(JUMP)), HEAT[0], WARM[1])]
    spots += [(float(across(JUMP, box)), *LOW) for box in SMALL.values()]
    marks = [
        curve(np.array([(x, top), (x, base)]), RED, 2, "(8pt, 5pt)")
        for x, top, base in spots
    ]
    return typeset.layer("".join(marks))


def uncovered(page: np.ndarray, ink: np.ndarray, time: float) -> None:
    """The part of the charts up to now."""
    for top, base, box in (
        (HEAT[0], WARM[1], (LEFT, RIGHT)),
        (*LOW, SMALL["rmsd"]),
        (*LOW, SMALL["bonds"]),
    ):
        part = slice(top, base), slice(box[0], round(float(across(time, box))))
        typeset.stamp(page[part], ink[part])


# The words that come and go. Each cue is (first frame, last frame, marks).


def swatch(x: float, color: str, name: str) -> str:
    square = np.array([(x, 858), (x + 22, 858), (x + 22, 880), (x, 880)])
    return sans(area(square, color) + level(877, 25, INK, name, x + 26, "left"))


def results() -> list[tuple]:
    cold, hot = (run.ends() for run in data.runs().values())
    held = comma(data.held(data.runs()["hot"]), 1)
    header = (
        level(891, 23.5, GREY, "4 primeros ns #sym.arrow.r 4 últimos", 89, "left")
        + level(891, 24, BLUE, f"*{COLD} K*", 494)
        + level(891, 24, RED, f"*{HOT} K*", 795)
    )
    cues = [
        (
            END_TABLE,
            sans(level(860, 27, RED, f"_a {HOT} K aguantó {held} ns antes de ceder_")),
        ),
        (END_TABLE + 3, sans(header)),
    ]
    rows = (
        ("hélice α y 3₁₀ (%)", 0),
        ("H-bond del esqueleto", 1),
        ("RMSD (Å)", 2),
        ("Rg (Å)", 2),
    )
    for index, (name, digits) in enumerate(rows):
        y = 922.6 + 30.6 * index
        marks = sans(level(y, 24.5, INK, name, 89, "left"))
        for values, x, color in ((cold[index], 494, BLUE), (hot[index], 795, RED)):
            first, last = (comma(value, digits) for value in values)
            for text, at, align in (
                (first, x - 28, "right"),
                ("→", x, "center"),
                (last, x + 28, "left"),
            ):
                marks += level(
                    y, 24, color, f'#text(font: "DejaVu Sans Mono")[{text}]', at, align
                )
        cues.append((END_TABLE + 14 + 13 * index, marks))
    return [(start, np.inf, marks) for start, marks in cues]


@lru_cache(maxsize=1)
def cues() -> tuple[tuple, ...]:
    same = level(245, 46.6, BLUE, f"*{COLD} K*", 651, "left")
    same += level(245, 23.5, GREY, "la misma corrida", 817, "left")
    other = level(245, 46.6, RED, f"*{HOT} K*", 651, "left")
    other += level(245, 23.5, GREY, "el salto", 817, "left")
    bond = "H-bond : #h(8pt) _r_#sub[DA] ≤ 0,35 nm #h(18pt) y #h(18pt) ∠(H-D-A) ≤ 30°"
    gone = SPLIT - 2
    spread = (
        'upright("RMSD")(t) = sqrt(1/N sum_(i=1)^N |bold(r)_i (t) - bold(r)_i^0|^2)'
    )
    size = 'R_g = sqrt((sum_i m_i |bold(r)_i - bold(r)_"cm"|^2) / (sum_i m_i))'
    return (
        (-FADE, SPLIT + FADE // 2, sans(same)),
        (SPLIT - FADE // 2, np.inf, sans(other)),
        (4, gone, sans(level(950, 27.5, INK, bond))),
        (78, gone, swatch(47, RED, KINDS[0])),
        (111, gone, swatch(296, GREEN, "el indol del Trp6")),
        (145, gone, swatch(560, PURPLE, "la jaula de prolinas")),
        (178, gone, swatch(844, OLIVE, "el puente salino")),
        (
            SPLIT + 8,
            398,
            formula(
                943,
                34,
                INK,
                f"chevron.l 1/2 m v^2 chevron.r = 3/2 k_B T #h(40pt) {COLD} thin upright(K) arrow.r.long {HOT} thin upright(K)",
            ),
        ),
        (404, 592, formula(943, 31, INK, spread)),
        (598, END_TABLE - 4, formula(943, 31, INK, size)),
        *results(),
    )


def clock(frame: int) -> str:
    text = f"t~=~{comma(data.time(frame), 2)}~ns"
    return level(832, 45.6, INK, f'#text(font: "DejaVu Sans Mono")[{text}]')


def paint(frame: int) -> np.ndarray:
    page = np.broadcast_to(PAPER, (1920, 1080, 3)).copy()
    typeset.stamp(page, furniture())
    time = data.time(frame)
    uncovered(page, strips(), time)
    uncovered(page, record(), time)
    if frame >= SPLIT:
        typeset.stamp(page, jump(), seen(frame, SPLIT - FADE))
    typeset.stamp(page, names())
    left, top, right, base = BOX
    with Image.open(data.SHOTS / f"{frame:04d}.png") as image:
        typeset.stamp(page[top:base, left:right], np.asarray(image.convert("RGBA")))
    for start, stop, marks in cues():
        if start < frame < stop:
            typeset.stamp(page, film.still(marks), seen(frame, start, stop))
    typeset.stamp(page, typeset.layer(clock(frame)))
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


def main() -> None:
    film.command("trpcage", reel, __doc__, FRAMES / FPS)


if __name__ == "__main__":
    main()

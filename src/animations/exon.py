"""How nsp14 of SARS-CoV-2 cuts a wrong nucleotide off the RNA, with two Mg ions."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from itertools import pairwise

import numpy as np

from animations import exon_page as sheet
from animations import film
from animations.exon_data import exon
from animations.exon_page import GREY, INK, PALE, RED
from animations.film import decimal
from animations.marks import curve, rule, smooth
from animations.typeset import formula, layer, level, stamp
from animations.video import FPS, paint_all

FRAMES = 750
WHY, HOW = 246, 450  # frames where the second and the third scenes start
SQUARE = 201, 162, 825, 855  # what the close-up shows, on the page
GREEN = "#35AE58"
TRACE = 590, 670  # frames in which the distances are drawn
LEFT, RIGHT, HIGH, BASE = 142, 952, 1155, 1402
SPAN = 2.5, 4.5  # Å, of the chart

OPENING = sheet.opening(
    "La exorribonucleasa nsp14",
    "corrección de errores en el ARN del SARS-CoV-2",
    f"dinámica molecular: {sheet.CREDIT}",
)


def why() -> str:
    return sheet.heading("Corrección de errores del ARN")


def parts() -> str:
    return sheet.legend(912)


def how() -> str:
    return sheet.heading("Catálisis con dos iones Mg#super[2+]")


def reaction() -> str:
    arrow = 'stretch(arrow.r, size: #112pt)^"nsp14"'
    return formula(
        1051,
        45,
        RED,
        f'"ARN"_n + "H"_2"O" space {arrow} space "ARN"_(n-1) + "NMP"',
    ) + level(
        1133,
        29.8,
        GREY,
        "hidrólisis del último nucleótido del extremo 3$prime$ (NMP: nucleósido monofosfato)",
    )


def errors() -> str:
    lines = (
        "la ARN polimerasa del virus a veces incorpora",
        "un nucleótido erróneo; nsp14 lo retira",
        "y la copia continúa sin el error",
    )
    return "".join(
        level(1278 + 41.5 * row, 39.7, INK, line) for row, line in enumerate(lines)
    )


def helper() -> str:
    return level(
        1464,
        32.5,
        GREY,
        "con su cofactor nsp10, la actividad de nsp14 aumenta $tilde.op$ 260 veces",
    ) + level(1494, 28.6, PALE, "\\(Riccio et al., J. Biol. Chem., 2022)")


def site() -> str:
    return (
        sheet.dot(66, 906, GREEN, "Mg#super[2+]", 33)
        + sheet.dot(419, 906, "#23252E", "residuos catalíticos", 31.3)
        + sheet.dot(772, 906, "#6B5B3C", "extremo 3$prime$ del ARN", 31.3)
    )


def distance() -> str:
    gap = exon().gap
    mean, spread = decimal(gap.mean(), 2), decimal(gap.std(), 2)
    value = f'd("Mg"^(2+) - "P"_(3\')) = {mean} plus.minus {spread} thick "Å"'
    return formula(1008, 44.6, RED, value) + level(
        1083,
        32.5,
        GREY,
        "distancia entre un ion Mg#super[2+] y el fósforo del enlace que se hidroliza",
    )


def across(index: np.ndarray | float) -> np.ndarray:
    return LEFT + np.asarray(index) * (RIGHT - LEFT) / len(exon().gap)


def chart() -> str:
    ys = [(float(np.interp(at, SPAN, (BASE, HIGH))), str(at)) for at in (3, 4)]
    starts = across(exon().starts)
    marks = [
        sheet.axes(HIGH, BASE, [], ys, ("", "$bold(d)$ (Å)")),
        level(BASE + 32, 33.4, GREY, "fotogramas de la simulación", 547),
    ]
    for count, (a, b) in enumerate(pairwise(starts), 1):
        marks.append(level(1174, 28.6, PALE, f"réplica {count}", (a + b) / 2))
        if count > 1:
            dots = curve(np.array([(a, HIGH), (a, BASE)]), PALE, 1.4, '"dotted"')
            marks.append(dots)
    return "".join(marks)


@lru_cache(maxsize=1)
def trace() -> np.ndarray:
    """One in five of the distances, as least and most in each column."""
    gap = exon().gap[::5]
    x = across(5 * np.arange(len(gap)))
    y = np.interp(gap, SPAN, (BASE, HIGH))
    column = x.astype(int)
    ends = [(y[column == one].min(), y[column == one].max()) for one in set(column)]
    return layer(
        "".join(
            rule(one + 0.5, low - 0.6, one + 0.5, high + 0.6, GREEN, 1.1)
            for one, (low, high) in zip(set(column), ends, strict=True)
        )
    )


def steady() -> str:
    return level(
        1592, 38.3, INK, "en las tres réplicas la distancia no cambia:"
    ) + level(1632, 38.3, INK, "el ion mantiene el fosfato en posición para el corte")


def residues() -> str:
    names = "Asp90", "Glu92", "Glu191", "Asp243", "His268", "Asp273"
    dot = "#h(0.3em)·#h(0.3em)"
    return level(1702, 28.6, PALE, f"residuos catalíticos: {dot.join(names)}")


def paint(frame: int) -> np.ndarray:
    page = sheet.blank()
    box = SQUARE if frame >= HOW else (0, sheet.TOP, 1080, 1380)
    sheet.put(page, "catalysis", frame, smooth((frame + 1) / 8), box)
    for marks, start in zip(OPENING, (60, 66, 90), strict=True):
        sheet.lay(page, marks, frame, start, WHY)
    for marks, start in (
        (why, 246),
        (parts, 255),
        (reaction, 282),
        (errors, 318),
        (helper, 366),
    ):
        sheet.lay(page, marks, frame, start, HOW + 6)
    for marks, start in (
        (how, 456),
        (site, 522),
        (distance, 552),
        (chart, 576),
        (steady, 648),
        (residues, 690),
    ):
        sheet.lay(page, marks, frame, start)
    if frame > TRACE[0]:
        drawn = np.interp(frame, TRACE, (LEFT, RIGHT))
        stamp(page[:, : int(drawn)], trace()[:, : int(drawn)])
    return sheet.finish(page, frame, FRAMES)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("exon", reel, __doc__, FRAMES / FPS)

"""How the two domains of nsp14 bend about the hinge that joins them."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import exon_page as sheet
from animations import film
from animations.exon_data import (
    EXON,
    MTASE,
    SWING,
    TUBES,
    Topology,
    bend,
    centres,
    exon,
    played,
)
from animations.exon_page import GREY, INK, PALE, RED
from animations.marks import area, circle, curve, rule, smooth
from animations.palette import comma
from animations.typeset import formula, layer, level, stamp
from animations.video import FPS, paint_all

FRAMES = 840
SPREAD, ANGLE = TUBES, SWING
DOTS = 262, 318  # frames in which the points of the chart come, from the left
ZERO, UNIT = 1470, 22.5  # page row of 0 Å, and pixels to an Å
DEGREES = 105, 160  # ends of the chart of the angles
HIGH, BASE = 1252, 1500
RUNS = "#161B33", "#2F4C7C", "#97A0C8"  # colour of each replica

OPENING = sheet.opening(
    "Movimiento de bisagra",
    "en la exorribonucleasa nsp14 del SARS-CoV-2",
    f"simulación de dinámica molecular: {sheet.CREDIT}",
)


def spread() -> str:
    return sheet.heading("Fluctuación de cada residuo")


def parts() -> str:
    return level(879, 32.4, GREY, "grosor del tubo proporcional al RMSF") + (
        sheet.legend(921)
    )


def meaning() -> str:
    mean = "chevron.l upright(bold(r))_i chevron.r"
    inside = f"lr(size: #100%, bar.v upright(bold(r))_i (t) - {mean} bar.v)^2"
    whole = f'"RMSF"_i = sqrt(lr(size: #130%, chevron.l thin {inside} chevron.r)_t)'
    return formula(1047, 44.1, RED, whole) + level(
        1130,
        32.4,
        GREY,
        "cuánto se aleja, en promedio, cada residuo de su posición media",
    )


def places() -> np.ndarray:
    """Column of the chart for each Cα: nsp14, a gap, and nsp10."""
    run = exon()
    number, cofactor = run.residues[run.wide], run.parts[run.wide] == "nsp10"
    return np.where(cofactor, 796 + (number - 1) * 1.126, 148 + (number - 1) * 1.126)


def chart() -> str:
    xs = [(148, "1"), (471, "287"), (738, "525"), (796, "1"), (941, "130")]
    ys = [(ZERO - UNIT * at, str(at)) for at in (0, 5, 10)]
    names = (
        (309, "ExoN", sheet.EXON),
        (605, "MTasa", sheet.MTASE),
        (867, "nsp10", sheet.NSP10),
    )
    return sheet.axes(1200, ZERO, xs, ys, ("residuo", "RMSF (Å)")) + "".join(
        level(1215, 34, color, name, x) for x, name, color in names
    )


@lru_cache(maxsize=1)
def points() -> np.ndarray:
    """The mean of the replicas as dots, over a band from the least to the most."""
    run, x = exon(), places()
    kinds = run.parts[run.wide]
    colors = {"exon": sheet.EXON, "mtase": sheet.MTASE, "nsp10": sheet.NSP10}
    low, high = (ZERO - UNIT * f(run.rmsf, axis=0) for f in (np.min, np.max))
    marks = []
    for chain in (kinds != "nsp10", kinds == "nsp10"):
        there = np.stack([x[chain], high[chain]], -1)
        back = np.stack([x[chain], low[chain]], -1)[::-1]
        marks.append(area(np.concatenate([there, back]), "#DADADA"))
    for at, mean, kind in zip(x, run.rmsf.mean(0), kinds, strict=True):
        spot = np.array([at, ZERO - UNIT * mean])
        marks.append(circle(spot, 1.9, f'fill: rgb("{colors[kind]}")'))
    return layer("".join(marks))


def mean(span: tuple[int, int]) -> str:
    run = exon()
    number = run.residues[run.wide]
    inside = (number >= span[0]) & (number <= span[1])
    inside &= run.parts[run.wide] != "nsp10"
    return comma(run.rmsf[:, inside].mean(), 1)


def values() -> str:
    return level(1605, 43.2, sheet.EXON, f"ExoN {mean(EXON)} Å", 323) + level(
        1605, 43.2, sheet.MTASE, f"MTasa {mean(MTASE)} Å", 756
    )


def block() -> str:
    return level(
        1657, 36.3, INK, "con el dominio exonucleasa fijo, la metiltransferasa"
    ) + level(1693, 36.3, INK, "se mueve en bloque · media de tres réplicas")


def angle() -> str:
    return sheet.heading("Ángulo de bisagra")


def balls() -> str:
    return level(
        915,
        31.4,
        GREY,
        "esferas negras: centros de ExoN, bisagra (residuos 288–299) y MTasa",
    )


def cosine() -> str:
    u, v = "upright(bold(u))", "upright(bold(v))"
    return formula(
        1020, 47.3, RED, f"cos theta = ({u} dot {v}) / (abs({u}) thin abs({v}))"
    ) + level(1115, 32.4, GREY, "*u*, *v*: de la bisagra a cada centro")


@lru_cache(maxsize=1)
def shown() -> np.ndarray:
    """The angle in each shown frame of the run."""
    run = exon()
    return bend(
        *centres(Topology(run.names, run.parts, run.residues), run.shown.astype(float))
    )


def column(degrees: np.ndarray | float) -> np.ndarray:
    return np.interp(degrees, DEGREES, (142, 952))


def shares() -> str:
    """How often each angle comes up in each replica."""
    run = exon()
    edges = np.arange(DEGREES[0], DEGREES[1] + 1.5, 1.5)
    counts = [
        np.histogram(run.angle[a:b], edges, density=True)[0]
        for a, b in zip(run.starts, run.starts[1:], strict=False)
    ]
    scale = 225 / np.max(counts)
    xs = [(float(column(at)), f"{at}°") for at in range(110, 161, 10)]
    marks = [
        sheet.axes(HIGH, BASE, xs, []),
        level(BASE + 70, 40, INK, "$bold(theta)$", 547),
    ]
    middles = column((edges[1:] + edges[:-1]) / 2)
    for count, (values, color) in enumerate(zip(counts, RUNS, strict=True)):
        line = np.stack([middles, 1488 - scale * values], -1)
        y = 1287 + 40 * count
        marks += [
            curve(line, color, 2.8),
            rule(165, y, 216, y, color, 2.8),
            level(y + 9, 28.6, INK, f"réplica {count + 1}", 235, "left"),
        ]
    return "".join(marks)


def swings() -> str:
    angle = exon().angle
    low, high = (5 * round(end / 5) for end in (angle.min(), angle.max()))
    return level(
        1633, 36.6, INK, f"$theta$ varía entre {low}° y {high}°: la metiltransferasa"
    ) + level(
        1667, 36.6, INK, "oscila sobre la bisagra mientras el sitio activo queda fijo"
    )


def key() -> str:
    return level(
        1723,
        26.8,
        PALE,
        "curvas: frecuencia de cada ángulo en las tres réplicas · "
        "línea roja: fotograma mostrado",
    )


def live(frame: int) -> str:
    """The angle of this frame, in figures and on the chart."""
    now = np.interp(played(frame), np.arange(len(shown())), shown())
    text = level(1180, 51.5, INK, f"$theta = {now:.0f}degree$")
    if frame < 522:
        return text
    x = float(column(now))
    return text + rule(x, HIGH, x, BASE, "#C4261D", 3)


def paint(frame: int) -> np.ndarray:
    page = sheet.blank()
    change = smooth((frame - SPREAD + 1) / 12)
    if frame < SPREAD:
        sheet.put(page, "hinge", frame, smooth((frame + 1) / 8))
    else:
        sheet.put(page, "hinge", frame, change if frame < ANGLE else 1)
    for marks, start in zip(OPENING, (48, 54, 60), strict=True):
        sheet.lay(page, marks, frame, start, 180)
    for marks, start in (
        (spread, 192),
        (parts, 204),
        (meaning, 234),
        (chart, 256),
        (values, 342),
        (block, 360),
    ):
        sheet.lay(page, marks, frame, start, ANGLE)
    if DOTS[0] < frame < ANGLE:
        drawn = int(np.interp(frame, DOTS, (142, 960)))
        seen = smooth((ANGLE - frame) / 12)
        stamp(page[:, :drawn], points()[:, :drawn], seen)
    for marks, start in (
        (angle, 456),
        (balls, 468),
        (cosine, 488),
        (shares, 516),
        (swings, 560),
        (key, 594),
    ):
        sheet.lay(page, marks, frame, start)
    if frame > 500:
        stamp(page, layer(live(frame)), smooth((frame - 500) / 12))
    return sheet.finish(page, frame, FRAMES)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("hinge", reel, __doc__, FRAMES / FPS)

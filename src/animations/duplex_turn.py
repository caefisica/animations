"""How far each step of a hybrid and of DNA turns, and how wide the groove is."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import duplex_data as data
from animations import duplex_page as sheet
from animations import duplex_view as view
from animations import film
from animations.duplex_page import BOX, GREY, RED, ramp
from animations.marks import area, circle, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 900
PLANE, MEANS = 450, 735  # hard cuts
LIT = (226, 238), (384, 398)  # the groove in yellow
RUNS = {"hybrid": "#C24E1C", "dna": "#2C6CA8"}
COLORS = {"hybrid": (view.RNA, view.PLAIN), "dna": (view.DNA, view.PLAIN)}
TRAIL = 150  # frames
X, Y = (24.5, 41.5), (4.62, 10.42)  # degrees and Å at the edges of the chart
LINE = "#111111"


def spot(turn, wide) -> np.ndarray:
    """Pixels of a twist and a width of the groove."""
    x = np.interp(turn, X, (BOX.left, BOX.right))
    return np.stack([x, np.interp(wide, Y, (BOX.base, BOX.top))], -1)


@lru_cache(maxsize=2)
def path(name: str) -> np.ndarray:
    """Twist and groove of a run at each time, in two columns."""
    run = sheet.duplex(name)
    return np.column_stack([data.twist(run), data.groove(run)])


def axes() -> str:
    xs = [(spot(turn, 5)[0], comma(turn, 1)) for turn in np.arange(25, 40.1, 2.5)]
    ys = [(spot(25, wide)[1], str(wide)) for wide in range(5, 11)]
    return sheet.chart(xs, ys, "giro por escalón (grados)", "surco menor (Å)")


def name() -> str:
    return sheet.title("Parámetros helicoidales")


def facts() -> str:
    systems = "híbrido RNA:DNA y dúplex de DNA", "misma secuencia"
    return sheet.under(*systems, "Amber OL15", sheet.length("hybrid"), size=22.7)


def meaning() -> str:
    gap = f'"{comma(data.PHOSPHATE, 1)}"'
    return (
        sheet.heading("Giro por escalón y surco menor")
        + sheet.red("$Omega$: giro entre pares consecutivos", 1094, 51.3)
        + sheet.note(f'surco menor $= d("P"_i, "P"_j) - {gap}$ Å', 1260, 46)
    )


def plane() -> str:
    forms = (
        "forma A: $Omega approx 32°$",
        'forma B: $Omega approx 36°$, surco $approx "5,9"$ Å',
    )
    return (
        sheet.heading("Trayectoria en el plano ($Omega$, surco)")
        + sheet.pair(*forms, 927, 33, RED, 78)
        + sheet.pair("híbrido en naranja", "dúplex de DNA en azul", 988, 34.5, GREY, 48)
        + axes()
    )


def mean(name: str) -> str:
    turn, wide = path(name).mean(0)
    return f'$Omega = "{comma(turn, 1)}"°$, surco $= "{comma(wide, 1)}"$ Å'


def means() -> str:
    return (
        sheet.heading(f"Promedios en {sheet.length('hybrid')}")
        + sheet.red(f"híbrido: {mean('hybrid')}", 931, 47)
        + sheet.note(f"DNA: {mean('dna')}", 995, 42)
        + axes()
    )


def middles() -> str:
    """The two mean points, their names and the line between them."""
    ends = {name: spot(*path(name).mean(0)) for name in RUNS}
    start, stop = ends["dna"], ends["hybrid"]
    way = (stop - start) / np.linalg.norm(stop - start)
    tip, side = stop - 13 * way, np.array([-way[1], way[0]])
    marks = rule(*(start + 13 * way), *tip, LINE, 2)
    marks += area(np.array([tip, *(tip - 13 * way + k * side for k in (-5, 5))]), LINE)
    for name, text in (("hybrid", "híbrido"), ("dna", "DNA")):
        ring = f'fill: rgb("{RUNS[name]}"), stroke: 2.4pt + rgb("#FFFFFF")'
        marks += circle(ends[name], 10, ring)
        x, y = ends[name] - (0, 56)
        marks += level(y, 35, RUNS[name], text, x=x)
    return marks


def points(page: np.ndarray, frame: int) -> None:
    drawn = sheet.Dots((int(BOX.left), int(BOX.top), int(BOX.right), int(BOX.base)))
    for name, color in RUNS.items():
        track = path(name)
        pace = (len(track) - 1) / (FRAMES - 1)
        if frame >= MEANS:
            some = track[:: max(len(track) // 3000, 1)]
            drawn.add(spot(*some.T), 2.1, color, 0.22)
            continue
        last = int(frame * pace) + 1
        first = max(int(max(frame - TRAIL, PLANE - 60) * pace), 0)
        some = track[first : last : max(round(pace / 3), 1)]
        drawn.add(spot(*some.T), 2.1, color, 0.32)

    if frame < MEANS:
        for name, color in RUNS.items():
            now = sheet.blend(path(name), frame, FRAMES)
            drawn.add(spot(*now)[None], 9, color, 1, rim="#FFFFFF")
    drawn.stamp(page)


def molecules(frame: int) -> np.ndarray:
    grown = ramp(frame, 186, 230)
    scale = 6.9 + 0.9 * grown
    lit = min(ramp(frame, *LIT[0]), 1 - ramp(frame, *LIT[1]))
    stage = sheet.stage()
    heights = {"hybrid": 296 - 104 * grown, "dna": 536 - 89 * grown}
    # Each molecule is drawn alone, and the two halves of the panel then meet.
    split = round(sheet.UNIT * (sum(heights.values()) / 2))
    halves = []
    for name, x in (("hybrid", 356), ("dna", 371)):
        run = sheet.duplex(name)
        places = sheet.blend(run.chain, frame, FRAMES)
        stage.view.clear()
        stage.view.cartoon(run, places, COLORS[name])
        if lit > 0:
            stage.view.groove(run, places, COLORS[name], lit)
        halves.append(stage.shot(frame, scale, (x, heights[name])))
    return np.vstack([halves[0][:split], halves[1][split:]])


def paint(frame: int) -> np.ndarray:
    page = sheet.blank()
    page[: sheet.PANEL[1]] = molecules(frame)
    if frame < PLANE:
        sheet.opening(page, frame, name, facts, meaning)
    else:
        sheet.lay(page, plane if frame < MEANS else means, 1)
        points(page, frame)
        sheet.lay(page, middles, ramp(frame, 850, 878))
    return sheet.finish(page)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return sheet.each(paint, frames)


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("duplex-turn", reel, __doc__, FRAMES / FPS)

"""How the sugars of an RNA strand and a DNA strand pucker in one duplex."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import duplex_data as data
from animations import duplex_page as sheet
from animations import duplex_view as view
from animations import film
from animations.duplex_page import GREY, RED, ramp
from animations.marks import area, circle, curve
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 840
DIAL, LAST = 420, 690  # hard cuts
NEAR = range(224, 407)  # the pair of bases, close up between two hard cuts
PAIR = 4
RNA, DNA = "#C24E1C", "#2C6CA8"
MIDDLE, REACH, TOP = np.array([540, 1371]), 206, 43.0  # pixels, and degrees of pucker
BOX = 320, 1150, 760, 1592
RUN = "hybrid"
TRAIL = 14  # frames


def on_dial(phase: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Pixels of a pucker: its phase clockwise from the top, its size outwards."""
    far = REACH * np.minimum(np.asarray(height) / TOP, 1)
    turn = np.radians(phase)
    return MIDDLE + np.stack([far * np.sin(turn), -far * np.cos(turn)], -1)


@lru_cache(maxsize=1)
def puckers() -> tuple[np.ndarray, np.ndarray]:
    return data.pucker(sheet.duplex(RUN))


def dial() -> str:
    marks = circle(
        MIDDLE, REACH, 'fill: rgb("#EFE8D8"), stroke: 1.6pt + rgb("#B9B29F")'
    )
    for (start, stop), color in ((data.NORTH, RNA), (data.SOUTH, DNA)):
        turns = np.linspace(start, stop, 40)
        edge = on_dial(turns, np.full(40, TOP))
        marks += area(np.vstack([MIDDLE, edge]), color + "33")
        middle = on_dial(np.array([(start + stop) / 2]), np.array([TOP]))[0]
        marks += curve(np.array([MIDDLE, middle]), color, 1.6, "(5pt, 4pt)")
    for turn in range(0, 360, 30):
        way = on_dial(np.array([turn, turn]), np.array([TOP, 0.94 * TOP]))
        marks += curve(way, "#B9B29F", 1.4)
    marks += level(1149, 34, RNA, "C3$'$-endo", x=612)
    return marks + level(1612, 34, DNA, "C2$'$-endo", x=612)


def formula() -> str:
    top = "(nu_4 + nu_1) - (nu_3 + nu_0)"
    low = "2 thin nu_2 thin (sin 36° + sin 72°)"
    return (
        sheet.heading("Fase de pseudorrotación $P$")
        + sheet.equation(f"tan P = frac({top}, {low})")
        + sheet.note("$nu_0 dots nu_4$: ángulos de torsión del anillo de ribosa")
    )


def twenty() -> str:
    ranges = "C3$'$-endo: $P = 0$–$36°$", "C2$'$-endo: $P = 144$–$180°$"
    strands = "hebra de RNA en naranja", "hebra de DNA en azul"
    return (
        sheet.heading("$P$ de los 20 nucleótidos")
        + sheet.pair(*ranges, 920, 38, RED, 84)
        + sheet.pair(*strands, 988, 34.5, GREY, 48)
        + dial()
    )


def shares() -> tuple[int, int, int]:
    """Percent of the RNA in C3'-endo and of the DNA in C2'-endo, here and in DNA."""
    phase, _ = puckers()
    alone, _ = data.pucker(sheet.duplex("dna"))
    rna, dna = phase[:, : data.PAIRS], phase[:, data.PAIRS :]
    parts = (
        data.share(rna, data.NORTH),
        data.share(dna, data.SOUTH),
        data.share(alone[:, data.PAIRS :], data.SOUTH),
    )
    return tuple(round(100 * part) for part in parts)


def spread() -> str:
    rna, dna, alone = shares()
    both = f"RNA: C3$'$-endo {rna}#h(0.17em)%", f"DNA: C2$'$-endo {dna}#h(0.17em)%"
    return (
        sheet.heading(f"Distribución de $P$ en {sheet.length(RUN)}")
        + sheet.pair(*both, 920, 38, RED, 88)
        + sheet.note(
            f"la misma hebra de DNA en un dúplex de DNA: C2$'$-endo {alone}#h(0.17em)%",
            988,
            29.5,
        )
        + dial()
    )


def name() -> str:
    return sheet.title("Fase de pseudorrotación")


def facts() -> str:
    return sheet.under(
        sheet.SEQUENCE, "Amber OL15", sheet.length(RUN), "300#h(0.17em)K"
    )


def dots(page: np.ndarray, frame: int) -> None:
    phase, height = puckers()
    pace = (len(phase) - 1) / (FRAMES - 1)
    drawn = sheet.Dots(BOX)
    last = int(frame * pace) + 1
    if frame < LAST:
        first = max(int((frame - TRAIL) * pace), 0)
        some, opacity = slice(first, last, max(round(pace / 1.5), 1)), 0.32
    else:
        # The whole run gathers by the end of the reel.
        seen = ramp(frame, LAST - 60, FRAMES - 20)
        some = slice(0, max(int(seen * len(phase)), 1), max(len(phase) // 400, 1))
        opacity = 0.10

    wave = height * np.exp(1j * np.radians(phase))
    now = sheet.blend(wave, frame, FRAMES)
    for strand, color in enumerate((RNA, DNA)):
        mine = slice(strand * data.PAIRS, (strand + 1) * data.PAIRS)
        cloud = on_dial(phase[some, mine].ravel(), height[some, mine].ravel())
        drawn.add(cloud, 2.6, color, opacity)
    for strand, color in enumerate((RNA, DNA)):
        mine = now[strand * data.PAIRS : (strand + 1) * data.PAIRS]
        large = on_dial(np.degrees(np.angle(mine)), np.abs(mine))
        drawn.add(large, 8.5, color, 1, rim="#F4EEDF")
    drawn.stamp(page)


def pose(frame: int) -> tuple[float, tuple[float, float]]:
    """Scale and place of the molecule, in the camera's measures."""
    if frame < NEAR.start:
        grown = ramp(frame, 186, 230)
        return 14.2 + 2.3 * grown, (378 - 8 * grown, 406 - 73 * grown)
    left = 1 - ramp(frame, 400, 422)
    return 13.8 + 5.5 * left, (377 - 7 * left, 295 + 29 * left)


def near_pose(frame: int) -> tuple[float, tuple[float, float]]:
    """The same for the pair, which the camera closes in on and leaves."""
    close = min(ramp(frame, 214, 238), 1 - ramp(frame, 394, 414))
    return 14.2 + 16.8 * close, (374 - 8 * close, 321 - 9 * close)


def molecule(frame: int) -> np.ndarray:
    run, stage = sheet.duplex(RUN), sheet.stage()
    places = sheet.blend(run.chain, frame, FRAMES)
    colors = view.RNA, view.DNA
    if frame not in NEAR:
        return stage.cartoon(run, places, colors, frame, *pose(frame))
    stage.view.clear()
    stage.view.pair(run, places, PAIR, colors)
    return stage.shot(frame, *near_pose(frame))


def paint(frame: int) -> np.ndarray:
    page = sheet.blank()
    page[: sheet.PANEL[1]] = molecule(frame)
    if frame < DIAL:
        sheet.opening(page, frame, name, facts, formula)
    else:
        sheet.lay(page, twenty if frame < LAST else spread, 1)
        dots(page, frame)
    return sheet.finish(page)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return sheet.each(paint, frames)


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("duplex-sugar", reel, __doc__, FRAMES / FPS)

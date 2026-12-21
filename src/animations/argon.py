"""Render the liquid argon reel: `python -m animations.argon [--out DIR]`."""

import argparse
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from animations import argon_sim as sim
from animations import argon_view as view
from animations import palette, typeset
from animations.palette import comma
from animations.typeset import line
from animations.video import FPS, encode

FRAMES = 800
RUN_FRAMES = 3 * FRAMES  # a longer run steadies the averages of the second chart
LAG = 17  # frames, the 2 ps displacements of the histogram
TARGET = (536, 192)  # panel pixels where the tagged atom starts
PANEL = (97, 195)  # left, top
CHUNK = 20
CRF = 23  # hundreds of moving edges make 31 MB at the default 18

INK, AXIS, LABEL, NOTE = "#111111", "#C2C2C2", "#333333", "#999999"
BLUE, FILL, RED, GHOST = "#2A4B8D", "#DAE1ED", "#B8372B", "#C6C6C6"

LEFT, RIGHT = 139, 941  # both charts
HIST_BASE, HIST_UNIT = 1394, 198
ALPHA_ZERO, ALPHA_UNIT, ALPHA_BASE, ALPHA_TOP = 1636, 1044, 1649.5, 1488
DECADE = 263.7

RAMP = 0.5  # seconds a text takes to come or go
CAPTIONS = [  # seconds, with both ramps inside
    (0.8, 5.2, "cada bola es un átomo de argón, y se mueve como se movió de verdad"),
    (5.5, 10.2, "el rojo es uno cualquiera; detrás lleva su camino"),
    (10.8, 15.8, "se mueve mucho y avanza poco: eso es ser un líquido"),
]
PEAK_NOTE = (0.6, 7.3)
RETURN_NOTE = 19.3
FADE_FRAMES = 18


def smooth(x: float) -> float:
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def shown(second: float, start: float, stop: float = np.inf) -> float:
    return smooth(min(second - start, stop - second) / RAMP)


def faded(color: str, opacity: float) -> str:
    return f"{color}{round(255 * opacity):02X}"


def curve(points: np.ndarray, color: str, width: float, dash: str = '"solid"') -> str:
    steps = ", ".join(f"curve.line(({x:.2f}pt, {y:.2f}pt))" for x, y in points[1:])
    x, y = points[0]
    return (
        f'#place(top + left, curve(stroke: (paint: rgb("{color}"), thickness: {width}pt, '
        f'join: "round", dash: {dash}), curve.move(({x:.2f}pt, {y:.2f}pt)), {steps}))\n'
    )


def area(points: np.ndarray, color: str) -> str:
    corners = ", ".join(f"({x:.2f}pt, {y:.2f}pt)" for x, y in points)
    return f'#place(top + left, polygon(fill: rgb("{color}"), {corners}))\n'


def rule(x0: float, y0: float, x1: float, y1: float, color: str) -> str:
    return curve(np.array([(x0, y0), (x1, y1)]), color, 1.6)


def circle(at: np.ndarray, radius: float, style: str) -> str:
    x, y = at - radius
    return f"#place(top + left, dx: {x:.2f}pt, dy: {y:.2f}pt, circle(radius: {radius}pt, {style}))\n"


def band(x0: float, y0: float, x1: float, y1: float, opacity: float) -> str:
    return (
        f"#place(top + left, dx: {x0}pt, dy: {y0}pt, rect(width: {x1 - x0}pt, "
        f'height: {y1 - y0}pt, fill: rgb("{faded(palette.PAPER, opacity)}")))\n'
    )


def histogram_points(s: np.ndarray, density: np.ndarray) -> np.ndarray:
    return np.stack(
        [LEFT + s / 3 * (RIGHT - LEFT), HIST_BASE - HIST_UNIT * density], axis=-1
    )


def alpha_points(ps: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return np.stack(
        [LEFT + (np.log10(ps) + 1) * DECADE, ALPHA_ZERO - ALPHA_UNIT * alpha], axis=-1
    )


def heading() -> str:
    return line(100, 75.3, INK, "*Argón líquido*") + line(
        140, 30.8, "#7A7A7A", f"{sim.N} átomos #h(63pt) {comma(94.4, 1)} K"
    )


def histogram(path: np.ndarray, frame: int) -> str:
    """Displacements over the last 2 ps against those of a random walk."""
    centres, density = sim.displacement_density(path, frame, LAG)
    random = histogram_points(centres, sim.maxwell(centres))
    ticks = [LEFT + v / 3 * (RIGHT - LEFT) for v in range(4)]
    return "".join([
        line(1127, 41.4, INK, "*¿se mueven al azar?*", x=LEFT, align="left"),
        line(1180, 31.8, INK, "*medido*", x=RIGHT, align="right"),
        line(1213, 31.8, BLUE, "*azar*", x=RIGHT, align="right"),
        area(random, FILL),
        rule(LEFT, HIST_BASE, RIGHT, HIST_BASE, AXIS),
        *(rule(x, HIST_BASE, x, HIST_BASE + 7, LABEL) for x in ticks),
        *(line(1424, 26, LABEL, f"{v}", x=x) for v, x in enumerate(ticks)),
        curve(random, BLUE, 2.6, dash="(9pt, 5pt)"),
        curve(histogram_points(centres, density), INK, 4),
    ])  # fmt: skip


def straying(ps: np.ndarray, alpha: np.ndarray, frame: int) -> str:
    """How far the displacements stray from random, up to the clock's own lag."""
    whole = alpha_points(ps, alpha)
    now = max(frame * sim.FRAME_PS, ps[0])
    head = np.array(
        [np.interp(np.log(now), np.log(ps), whole[:, axis]) for axis in (0, 1)]
    )
    done = np.vstack([whole[ps < now], head])
    peak = int(alpha.argmax())
    decades = [
        (LEFT + k * DECADE, label) for k, label in enumerate(("0,1", "1", "10", "100"))
    ]
    tenth = ALPHA_ZERO - 0.1 * ALPHA_UNIT
    parts = [
        line(1469, 41.4, INK, "*cuánto se apartan*", x=LEFT, align="left"),
        rule(LEFT, ALPHA_TOP, LEFT, ALPHA_BASE, AXIS),
        rule(LEFT, ALPHA_BASE, RIGHT, ALPHA_BASE, AXIS),
        rule(LEFT - 7, ALPHA_ZERO, RIGHT, ALPHA_ZERO, "#8E8E8E"),
        rule(LEFT - 7, tenth, LEFT, tenth, LABEL),
        *(rule(x, ALPHA_BASE, x, ALPHA_BASE + 7, LABEL) for x, _ in decades),
        *(line(1680, 26, LABEL, label, x=x) for x, label in decades),
        line(tenth + 9, 26, LABEL, "0,1", x=LEFT - 11, align="right"),
        line(ALPHA_ZERO + 9, 25.3, LABEL, "0 = azar", x=LEFT - 11, align="right"),
        line(1711, 24, "#A8A8A8", "picosegundos"),
        curve(whole, GHOST, 2.4),
    ]
    if len(done) > 1:
        parts.append(curve(done, RED, 4.2))
    if now >= ps[peak]:
        parts.append(circle(whole[peak], 17, f'stroke: 2.6pt + rgb("{RED}")'))
    dot = f'fill: rgb("{RED}"), stroke: 3pt + rgb("{palette.PAPER}")'
    parts.append(circle(head, 9.5, dot))
    second = frame / FPS
    notes = [
        (shown(second, *PEAK_NOTE), f"*más se apartan a los {comma(ps[peak], 1)} ps*"),
        (shown(second, RETURN_NOTE), "*y vuelven al azar*"),
    ]
    parts += [
        line(1527, 31, faded(RED, opacity), words, x=RIGHT, align="right")
        for opacity, words in notes
        if opacity
    ]
    return "".join(parts)


def over_panel(frame: int) -> str:
    """The clock and the caption, each on a band that keeps it readable."""
    clock = f"*_t_ = {comma(frame * sim.FRAME_PS, 1)} ps*"
    parts = [
        band(653, 195, 983, 290, 0.94),
        line(261, 53.5, INK, clock, x=966, align="right"),
    ]
    for start, stop, words in CAPTIONS:
        if opacity := shown(frame / FPS, start, stop):
            fill = f'rgb("{faded(palette.PAPER, 0.92 * opacity)}")'
            text = f"#box(fill: {fill}, outset: (x: 18pt, top: 39pt, bottom: 20pt))[{words}]"
            parts.append(line(981, 34.2, faded(INK, opacity), text))
    return "".join(parts)


def credits_line() -> str:
    gap = "#h(60pt)"
    return line(1769, 25.1, NOTE, f"numpy {gap} Lennard-Jones {gap} NVE sin termóstato")


def render(
    path: np.ndarray, ps: np.ndarray, alpha: np.ndarray, frames: range
) -> list[np.ndarray]:
    paper = view.hex_rgb(palette.PAPER)
    tagged = view.pick_tagged(path, TARGET)
    x, y = PANEL
    images = []
    for frame, panel in zip(frames, view.panels(path, tagged, frames), strict=True):
        page = np.broadcast_to(paper, (1920, 1080, 3)).copy()
        page[y : y + view.SIZE, x : x + view.SIZE] = panel
        ink = typeset.layer(
            heading()
            + over_panel(frame)
            + histogram(path, frame)
            + straying(ps, alpha, frame)
            + credits_line()
        ).astype(float)
        page += ink[..., 3:] / 255 * (ink[..., :3] - page)
        gone = smooth((frame - (FRAMES - 1 - FADE_FRAMES)) / FADE_FRAMES)
        page += gone * (paper - page)
        images.append(np.rint(page).astype(np.uint8))
    return images


def reel(path: np.ndarray, frames: range) -> Iterator[np.ndarray]:
    lags = sim.lag_grid(FRAMES)
    alpha = sim.non_gaussian(path, lags)
    ps = lags * sim.FRAME_PS
    chunks = [frames[i : i + CHUNK] for i in range(0, len(frames), CHUNK)]
    paint = partial(render, path[:FRAMES], ps, alpha)
    workers = max(os.cpu_count() // 2, 1)
    with ProcessPoolExecutor(workers) as pool:
        for images in pool.map(paint, chunks, buffersize=workers):
            yield from images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media"))
    parser.add_argument(
        "--stills", type=int, nargs="*", help="write these frames as PNG instead"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = sim.trajectory(RUN_FRAMES, args.out / "argon_traj.npy")
    if args.stills:
        for frame, image in zip(args.stills, reel(path, args.stills), strict=True):
            Image.fromarray(image).save(args.out / f"argon-{frame:03d}.png")
        return
    video = args.out / "argon.mp4"
    encode(reel(path, range(FRAMES)), video, CRF)
    print(video)


if __name__ == "__main__":
    main()

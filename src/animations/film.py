"""What the films of several scenes share: captions, title card, axes and page."""

import argparse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, typeset
from animations.marks import curve, rule, shown, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, encode

FADE, SCENE_FADE = 0.28, 0.45  # seconds, for one caption and for a whole scene
SCENE_ENDS = 18.97, 29.97
CARD = 6.16, 8.02
SECONDS = 45

INK, NOTE, GREY = "#111111", "#606060", "#5E5E5E"
RED, BLUE = "#8F2A20", "#1F4E9E"

still = lru_cache(maxsize=16)(typeset.layer)


@dataclass(frozen=True)
class Frame:
    """The box of a chart, in page pixels."""

    left: float = 165
    right: float = 952
    top: float = 1282
    base: float = 1732


def decimal(value: float, digits: int) -> str:
    """A number inside Typst maths, where a bare comma would add a space."""
    return comma(value, digits).replace(",", '","')


def on_page(second: float, start: float, stop: float) -> float:
    """Opacity of a mark that comes alone and goes alone or with its scene."""
    ramp = SCENE_FADE if stop in SCENE_ENDS else FADE
    return min(shown(second, start, ramp=FADE), smooth((stop - second) / ramp))


def low(
    equation: str, size: float, note: str, y: float = 1581, note_y: float = 1722
) -> str:
    """Words under the scene when it fills the page."""
    return formula(y, size, RED, equation) + level(note_y, 32, NOTE, note)


def high(
    equation: str,
    size: float,
    note: str,
    y: float = 1090,
    note_y: float = 1208,
    note_size: float = 32,
) -> str:
    """Words between the small scene and the chart."""
    return formula(y, size, RED, equation) + level(note_y, note_size, NOTE, note)


def axes(
    xs: list[tuple[float, str]],
    ys: list[tuple[float, str]],
    x_title: str = "",
    y_title: str = "",
    title_at: tuple[float, float] = (67, 1507),
    frame: Frame = Frame(),
    size: float = 27,
    y_size: float = 27,
    title_size: float = 36,
) -> str:
    """Frame, ticks at page positions, and the two titles."""
    left, right, base = frame.left, frame.right, frame.base
    marks = [
        rule(left, frame.top, left, base, INK, 2),
        rule(left, base, right, base, INK, 2),
        *(rule(x, base, x, base + 8, INK, 2) for x, _ in xs),
        *(level(base + 33, size, INK, name, x=x) for x, name in xs),
        *(rule(left - 8, y, left, y, INK, 2) for y, _ in ys),
        *(
            level(y + y_size / 3, y_size, INK, name, x=left - 14, align="right")
            for y, name in ys
        ),
    ]
    if x_title:
        title = level(base + 78, title_size, INK, f"*{x_title}*", x=(left + right) / 2)
        marks.append(title)
    if y_title:
        marks.append(vertical(title_at, title_size, f"*{y_title}*"))
    return "".join(marks)


def vertical(at: tuple[float, float], size: float, text: str) -> str:
    """Words that read upwards, centred on a point of the page."""
    return (
        f"#place(top + left, dx: {at[0] - 600}pt, dy: {at[1] - 600}pt, box(width: 1200pt, "
        "height: 1200pt, align(center + horizon, rotate(-90deg, "
        f'text(size: {size}pt, fill: rgb("{INK}"))[{text}]))))\n'
    )


def clipped(points: np.ndarray, frame: Frame, color: str, width: float, *dash) -> str:
    """A curve that goes from left to right, cut where it leaves the chart."""
    x = np.linspace(points[0, 0], points[-1, 0], 4 * len(points))
    y = np.interp(x, *points.T)
    inside = np.flatnonzero((y >= frame.top) & (y <= frame.base))
    runs = np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1)
    return "".join(
        curve(np.column_stack([x[run], y[run]]), color, width, *dash)
        for run in runs
        if len(run) > 1
    )


def dashed(start: Sequence[float], stop: Sequence[float], color: str = INK) -> str:
    return curve(np.array([start, stop]), color, 2, "(11pt, 7pt)")


def veil(
    page: np.ndarray, opacity: float, top: float = 790, bottom: float = 1115
) -> None:
    """A soft white band behind words over the scene."""
    rows = np.arange(1920)
    edge = np.clip(np.minimum(rows - top, bottom - rows) / 90, 0, 1)
    cover = 0.86 * opacity * edge * edge * (3 - 2 * edge)
    page += cover[:, None, None] * (canvas.PAPER - page)


def compose(
    second: float,
    scene: np.ndarray,
    title: str,
    cues: list[tuple[float, float, str]],
    moving: list[tuple[float, str]],
    top: int = canvas.TOP,
    card: tuple[float, float] = CARD,
    titled: float = 8.2,
) -> np.ndarray:
    """One frame: the scene, its title, and the marks. `cues` are (start, stop, marks)."""
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    page[top : top + len(scene)] = scene
    if opacity := on_page(second, *card):
        veil(page, opacity)
    if opacity := shown(second, titled, ramp=SCENE_FADE):
        typeset.stamp(page, still(level(82, 53, INK, title)), opacity)
    for start, stop, marks in cues:
        if opacity := on_page(second, start, stop):
            typeset.stamp(page, still(marks), opacity)
    for opacity, marks in moving:
        if opacity and marks:
            typeset.stamp(page, typeset.layer(marks), opacity)
    last = SECONDS - 1 / FPS
    gone = smooth((second - last + 0.45) / 0.45)
    page += gone * (canvas.PAPER - page)
    return np.rint(page).astype(np.uint8)


def command(
    name: str,
    reel: Callable[[Sequence[int]], Iterator[np.ndarray]],
    about: str,
    seconds: float = SECONDS,
    crf: int = 18,
) -> None:
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("--out", type=Path, default=Path("media"))
    parser.add_argument(
        "--stills", type=int, nargs="*", help="write these frames as PNG instead"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stills:
        for frame, image in zip(args.stills, reel(args.stills), strict=True):
            Image.fromarray(image).save(args.out / f"{name}-{frame:04d}.png")
        return
    video = args.out / f"{name}.mp4"
    encode(reel(range(round(seconds * FPS))), video, crf)
    print(video)

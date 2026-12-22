"""What the reels about simulated matter share: their page, texts and drawings."""

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from animations import canvas, typeset
from animations.film import INK, NOTE, Frame
from animations.marks import area, rule, smooth
from animations.typeset import formula, level

RUST, NAVY = "#A8452A", "#234F9C"
SOFT, SHADE = "#4C4C4C", "#E1E8F1"
CHART = Frame(158, 937, 1275, 1581)
SMALL = Frame(158, 638, 1275, 1581)
LEAVES = 8  # frames

Marks = Callable[[], str]
Picture = tuple[np.ndarray, float]


def caption(text: str) -> str:
    return level(989, 36, SOFT, f"*{text}*")


def grey(text: str) -> str:
    return level(1189, 30.5, "#8A8A8A", text)


def rust(size: float, body: str) -> str:
    return formula(1060, size, RUST, body)


def titled(text: str, size: float = 47.3, y: float = 122) -> str:
    return level(y, size, INK, text, x=73, align="left") + rule(
        72, 171, 1008, 171, "#D4D6DE", 1.8
    )


def card(text: str) -> str:
    name = level(604, 55.5, INK, "*DINÁMICA MOLECULAR*")
    return name + level(656, 33, SOFT, f"*{text}*")


def mono(y: float, size: float, color: str, text: str, x: float, align: str) -> str:
    text = text.replace(" ", "~")
    body = f'#text(font: "DejaVu Sans Mono")[{text}]'
    return level(y, size, color, body, x=x, align=align)


def table(rows: Sequence[tuple[str, str]]) -> str:
    return "".join(
        mono(1303 + 31 * i, 18, NOTE, text, x, "left")
        for i, row in enumerate(rows)
        for x, text in zip((679, 802), row, strict=True)
        if text
    )


def shaded(
    frame: Frame,
    color: str = SHADE,
    left: float | None = None,
    right: float | None = None,
) -> str:
    left, right = left or frame.left, right or frame.right
    ends = [
        (left, frame.top),
        (right, frame.top),
        (right, frame.base),
        (left, frame.base),
    ]
    return area(np.array(ends), color)


def arrow(start, stop, color: str, width: float, head: float) -> str:
    start, stop = np.array(start, float), np.array(stop, float)
    long = np.linalg.norm(stop - start)
    if long < 1:
        return ""
    way = (stop - start) / long
    side = np.array([-way[1], way[0]]) * head * 0.42
    neck = stop - way * min(head, long)
    return rule(*start, *neck, color, width) + area(
        np.array([stop, neck + side, neck - side]), color
    )


def both(at, reach, color: str) -> str:
    """An arrow with two heads, centred at `at`."""
    at, reach = np.array(at, float), np.array(reach, float)
    return arrow(at, at + reach, color, 4, 13) + arrow(at, at - reach, color, 4, 13)


class Sheet:
    """A picture drawn three times larger, for smooth edges."""

    FINE = 3
    LINE = "#34383E"

    def __init__(self, view: tuple[int, int, int, int]) -> None:
        self.size = (view[2] - view[0], view[3] - view[1])
        large = tuple(self.FINE * side for side in self.size)
        self.image = Image.new("RGB", large, tuple(int(c) for c in canvas.PAPER))
        self.pen = ImageDraw.Draw(self.image)

    def disc(self, at: np.ndarray, radius: float, color: str) -> None:
        (x, y), r = self.FINE * np.asarray(at), self.FINE * radius
        self.pen.ellipse([x - r, y - r, x + r, y + r], fill=color)

    def stroke(self, a: np.ndarray, b: np.ndarray, width: float, color: str) -> None:
        ends = [*(self.FINE * np.asarray(a)), *(self.FINE * np.asarray(b))]
        self.pen.line(ends, fill=color, width=round(self.FINE * width))

    def molecule(self, sites: np.ndarray, colored: bool) -> None:
        """One water, from the places of its O and its two H."""
        oxygen, hydrogen = ("#B8402C", "#C48A78") if colored else ("#989BA0", "#A9ACB1")
        for at in sites[1:]:
            self.disc(at, 2.9, self.LINE)
            self.disc(at, 1.4, hydrogen)
        self.disc(sites[0], 4.8, self.LINE)
        self.disc(sites[0], 3.1, oxygen)

    def picture(self) -> np.ndarray:
        small = self.image.resize(self.size, Image.Resampling.BOX)
        return np.asarray(small, float)


@lru_cache(maxsize=48)
def still(marks: Marks) -> np.ndarray:
    return typeset.layer(marks())


def lay(page: np.ndarray, picture: np.ndarray, seen: float, view) -> None:
    left, top, right, bottom = view
    box = page[top:bottom, left:right]
    box += seen * (picture - box)


def compose(
    frame: int,
    last: int,
    shown: Picture | None,
    view: tuple[int, int, int, int],
    cues: Sequence[tuple[int, int, int, Marks]],
    moving: Sequence[tuple[int, int, Callable[[int], str]]],
    chart: Picture | None = None,
    where: tuple[int, int, int, int] = (0, 0, 0, 0),
    paper: np.ndarray = canvas.PAPER,
) -> np.ndarray:
    """One frame: the picture in its `view`, the still cues and the moving marks.

    A cue is (start, stop, frames to come, marks). A `chart` is a second
    picture, laid over the cues and under the moving marks.
    """
    page = np.broadcast_to(paper, (1920, 1080, 3)).copy()
    if shown:
        lay(page, *shown, view)
    for start, stop, ramp, marks in cues:
        leaves = min(LEAVES, ramp)
        if opacity := smooth(min((frame - start + 1) / ramp, (stop - frame) / leaves)):
            typeset.stamp(page, still(marks), opacity)
    if chart:
        lay(page, *chart, where)
    for start, stop, marks in moving:
        opacity = smooth(min((frame - start + 1) / 5, (stop - frame) / LEAVES))
        if opacity and (now := marks(frame)):
            typeset.stamp(page, typeset.layer(now), opacity)
    page += (1 - smooth((last - frame) / 12)) * (paper - page)
    return np.rint(page).astype(np.uint8)

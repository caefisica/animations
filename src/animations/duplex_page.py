"""What the three reels on the duplexes share: page, words, clock and drawing."""

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from animations import duplex_view as view
from animations import typeset
from animations.duplex_data import DATA, Duplex
from animations.film import Frame, vertical
from animations.marks import area, faded, rule, smooth
from animations.typeset import formula, level

PAPER = "#E3DCC9"
GROUND = np.array([0xE3, 0xDC, 0xC9], float)
INK, RED, GREY = "#231F18", "#8E1F1A", "#6B6557"
LIGHT, FAINT = "#EFE8D8", "#A79F8B"
BOX = Frame(177, 910, 1064, 1678)
PANEL = (1080, 990)  # pixels of the molecule at the top of the page
UNIT = 1.5  # page pixels to a pixel of the camera's measures
BLUR = 1.2  # frames
HEADS = 182, 208  # the title gives way to the first heading
TITLE, UNDER = (13, 34), (15, 33)
SEQUENCE = "r(GAAGAGAAGC)#h(-0.05em)·#h(-0.05em)d(GCTTCTCTTC)"

Marks = Callable[[], str]


@lru_cache(maxsize=4)
def duplex(name: str) -> Duplex:
    return Duplex(DATA / f"{name}.npz")


def length(name: str) -> str:
    """How long the run is, as the page says it."""
    span = duplex(name).times[-1]
    return "1#h(0.17em)$mu$s" if round(span) == 1000 else f"{span:.0f}#h(0.17em)ns"


def blend(values: np.ndarray, frame: float, frames: int) -> np.ndarray:
    """Values at a frame of the reel, which spans the run, without its shiver."""
    pace = (len(values) - 1) / (frames - 1)
    at, wide = frame * pace, BLUR * pace
    low = max(int(at - 3 * wide), 0)
    near = np.arange(low, min(int(at + 3 * wide) + 2, len(values)))
    weight = np.exp(-(((near - at) / wide) ** 2) / 2)
    return np.tensordot(weight / weight.sum(), values[near], 1)


def ramp(frame: float, start: float, stop: float) -> float:
    return smooth((frame - start) / (stop - start))


def heading(text: str) -> str:
    return level(83, 60, INK, text)


def title(text: str, size: float = 72.5) -> str:
    return level(1135, size, INK, f"*{text}*")


def under(*parts: str, size: float = 29) -> str:
    return level(1215, size, RED, "#h(1.15em)".join(parts))


def equation(body: str, size: float = 66.5, y: float = 1078) -> str:
    return formula(y, size, RED, body)


def note(text: str, y: float = 1253, size: float = 33) -> str:
    return level(y, size, GREY, text)


def red(text: str, y: float, size: float) -> str:
    return level(y, size, RED, text)


def chart(
    xs: Sequence[tuple[float, str]],
    ys: Sequence[tuple[float, str]],
    x_name: str,
    y_name: str,
    ground: bool = True,
) -> str:
    """The panel of a chart, its ticks at page pixels and the names of its axes."""
    left, right, top, base = BOX.left, BOX.right, BOX.top, BOX.base
    marks = []
    if ground:
        corners = [(left, top), (right, top), (right, base), (left, base)]
        marks.append(area(np.array(corners), LIGHT))
    for x, text in xs:
        marks.append(rule(x, base, x, base + 6, FAINT, 1.4))
        marks.append(level(base + 30, 27, GREY, text, x=x))
    for y, text in ys:
        marks.append(rule(left - 6, y, left, y, FAINT, 1.4))
        marks.append(level(y + 9, 27, GREY, text, x=left - 11, align="right"))
    marks.append(level(base + 68, 34, INK, x_name, x=(left + right) / 2))
    return "".join(marks) + vertical((124, (top + base) / 2), 34, y_name)


def pair(left: str, right: str, y: float, size: float, color: str, gap: float) -> str:
    return level(y, size, color, f"{left}#h({gap}pt){right}")


@lru_cache(maxsize=24)
def still(marks: Marks) -> np.ndarray:
    return typeset.layer(marks())


def lay(page: np.ndarray, marks: Marks, opacity: float) -> None:
    if opacity > 0:
        typeset.stamp(page, still(marks), opacity)


def opening(page: np.ndarray, frame: int, name: Marks, facts: Marks, *later) -> None:
    """The title card, and the words that follow it."""
    leaves = 1 - ramp(frame, HEADS[0], HEADS[1] - 10)
    lay(page, name, min(ramp(frame, *TITLE), leaves))
    lay(page, facts, min(ramp(frame, *UNDER), leaves))
    for marks in later:
        lay(page, marks, ramp(frame, HEADS[0] + 6, HEADS[1]))


class Dots:
    """Discs drawn three times larger over the page, for smooth edges."""

    FINE = 3

    def __init__(self, box: tuple[int, int, int, int]) -> None:
        self.box = box
        size = (self.FINE * (box[2] - box[0]), self.FINE * (box[3] - box[1]))
        self.image = Image.new("RGBA", size, (0, 0, 0, 0))

    def add(
        self,
        places: np.ndarray,
        radius: float,
        color: str,
        opacity: float = 1,
        rim: str | None = None,
    ) -> None:
        if len(places) == 0:
            return
        over = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        pen = ImageDraw.Draw(over)
        fill = faded(color, opacity)
        corner = np.array(self.box[:2])
        for x, y in self.FINE * (np.asarray(places) - corner):
            r = self.FINE * radius
            edge = {"outline": rim, "width": self.FINE} if rim else {}
            pen.ellipse([x - r, y - r, x + r, y + r], fill=fill, **edge)
        self.image = Image.alpha_composite(self.image, over)

    def stamp(self, page: np.ndarray, opacity: float = 1) -> None:
        left, top, right, bottom = self.box
        small = self.image.resize((right - left, bottom - top), Image.Resampling.BOX)
        typeset.stamp(page[top:bottom, left:right], np.asarray(small), opacity)


class Stage:
    """The molecule on its panel, one scene for each process."""

    def __init__(self, size: tuple[int, int] = PANEL) -> None:
        self.view = view.View(size, PAPER)

    def cartoon(
        self, run: Duplex, places: np.ndarray, colors, frame: float, scale: float, at
    ) -> np.ndarray:
        self.view.clear()
        self.view.cartoon(run, places, colors)
        return self.shot(frame, scale, at)

    def shot(self, frame: float, scale: float, at) -> np.ndarray:
        where = (UNIT * at[0], UNIT * at[1])
        return self.view.frame(view.pose(frame), UNIT * scale, where).astype(float)


@lru_cache(maxsize=1)
def stage() -> Stage:
    return Stage()


def blank() -> np.ndarray:
    return np.broadcast_to(GROUND, (1920, 1080, 3)).copy()


def finish(page: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def each(paint: Callable[[int], np.ndarray], frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]

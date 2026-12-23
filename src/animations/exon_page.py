"""What the two reels on nsp14 share: page, words and the frames of the molecule."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import typeset
from animations.film import vertical
from animations.marks import circle, rule, smooth
from animations.typeset import level

SHOTS = Path("media/exon")
TOP = 80  # row of the page where the frames of the molecule start
INK, RED, GREY, PALE = "#141414", "#B53A2D", "#7D7D7D", "#9C9C9C"
EXON, MTASE, NSP10, RNA = "#C0492F", "#3F68A8", "#CF962C", "#B0A996"
CREDIT = "Amaro Lab · Moeller et al., PNAS 2022"

Marks = Callable[[], str]


@lru_cache(maxsize=48)
def ink(marks: Marks) -> np.ndarray:
    return typeset.layer(marks())


def blank() -> np.ndarray:
    return np.full((1920, 1080, 3), 255.0)


def lay(
    page: np.ndarray, marks: Marks, frame: float, start: float, stop: float = np.inf
) -> None:
    """Marks that come from `start`, over 12 frames, and are gone at `stop`."""
    seen = smooth(min((frame - start) / 12, (stop - frame) / 12))
    if seen:
        typeset.stamp(page, ink(marks), seen)


def put(
    page: np.ndarray,
    reel: str,
    frame: int,
    seen: float = 1,
    box: tuple[int, int, int, int] = (0, TOP, 1080, TOP + 1300),
) -> None:
    """Lay a frame of the molecule, cut to a box (left, top, right, bottom)."""
    if not seen:
        return
    left, top, right, bottom = box
    with Image.open(SHOTS / reel / f"{frame:04d}.png") as image:
        whole = image.convert("RGBA").crop((left, top - TOP, right, bottom - TOP))
    typeset.stamp(page[top:bottom, left:right], np.asarray(whole), seen)


def finish(page: np.ndarray, frame: int, frames: int) -> np.ndarray:
    """The last ten frames fade to the bare page."""
    page += smooth((frame - frames + 11) / 10) * (255 - page)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def heading(text: str) -> str:
    return level(84, 52.4, INK, text)


def opening(name: str, about: str, source: str) -> list[Marks]:
    return [
        lambda: level(1458, 73, INK, f"*{name}*"),
        lambda: level(1522, 44.5, RED, about),
        lambda: level(1587, 31.6, GREY, source),
    ]


def dot(x: float, y: float, color: str, text: str, size: float = 36.7) -> str:
    """An entry of a legend."""
    mark = circle(np.array([x, y - size / 3]), 9.5, f'fill: rgb("{color}")')
    return mark + level(y, size, INK, text, x + 23, "left")


def legend(y: float) -> str:
    return (
        dot(179, y, EXON, "exonucleasa (ExoN)")
        + dot(179, y + 34, NSP10, "cofactor nsp10")
        + dot(629, y, MTASE, "metiltransferasa (MTasa)")
        + dot(629, y + 34, RNA, "ARN")
    )


def axes(
    top: float,
    base: float,
    xs: Sequence[tuple[float, str]],
    ys: Sequence[tuple[float, str]],
    titles: tuple[str, str] = ("", ""),
) -> str:
    """Two lines from x 142 to 952, with ticks at page positions."""
    marks = [rule(142, base, 952, base, INK, 1.6)]
    if ys:
        marks.append(rule(142, top, 142, base, INK, 1.6))
    for x, name in xs:
        marks += [
            rule(x, base, x, base + 6, INK, 1.6),
            level(base + 31, 31, INK, name, x),
        ]
    for y, name in ys:
        marks += [
            rule(136, y, 142, y, INK, 1.6),
            level(y + 10, 31, INK, name, 134, "right"),
        ]
    across, up = titles
    if across:
        marks.append(level(base + 70, 36, INK, f"*{across}*", 547))
    if up:
        marks.append(vertical((75, (top + base) / 2), 36, f"*{up}*"))
    return "".join(marks)

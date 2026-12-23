"""The main protease of SARS-CoV-2 and its inhibitor N3 through 200 ns."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.marks import circle, curve, rule
from animations.palette import comma
from animations.protease_data import BOXES, EVERY, SHOTS, STEP, protease
from animations.typeset import layer, level
from animations.video import FPS, paint_all

FRAMES = 500
INK, GREY, PALE, ORANGE = "#141414", "#858585", "#ABABAB", "#D9822B"
AXIS, REST = "#5F5F5F", "#C6C6C6"
LEFT, UNIT = 637, 329 / 200  # page column of the first instant, pixels to a ns
ZERO, RISE = 1494, 62.2  # page row of 0 Å, pixels to an Å


@lru_cache(maxsize=1)
def traces() -> dict[str, np.ndarray]:
    """The two curves of the chart on the page, by colour."""
    run = protease()
    across = LEFT + UNIT * STEP * EVERY * np.arange(FRAMES)
    return {
        color: np.stack([across, ZERO - RISE * trace], -1)
        for color, trace in ((INK, run.protein), (ORANGE, run.ligand))
    }


def chart() -> str:
    marks = [curve(line, REST, 1.9) for line in traces().values()]
    marks += [
        rule(LEFT, 1275, LEFT, 1503, AXIS, 1.6),
        rule(LEFT, 1503, LEFT + 200 * UNIT, 1503, AXIS, 1.6),
    ]
    for time, name in ((0, "0"), (100, "100"), (200, "200 ns")):
        x = LEFT + time * UNIT
        marks += [rule(x, 1503, x, 1509, AXIS, 1.6), level(1530, 24, AXIS, name, x)]
    for value, name in ((0, "0"), (3.2, "3,2 Å")):
        y = ZERO - RISE * value
        marks += [
            rule(LEFT - 6, y, LEFT, y, AXIS, 1.6),
            level(y + 8, 24, AXIS, name, LEFT - 9, "right"),
        ]
    return "".join(marks)


@lru_cache(maxsize=1)
def still() -> np.ndarray:
    """What stays the same in every frame."""
    words = [
        (78, 42.8, INK, "Proteasa principal del SARS-CoV-2 con el inhibidor N3", 540),
        (1768, 27.3, GREY, "el sitio del inhibidor", 297),
        (1224, 22.6, GREY, "306 C#sym.alpha", 689),
        (1251, 22.6, GREY, "del protómero", 689),
        (1224, 22.6, ORANGE, "49 átomos", 896),
        (1251, 22.6, ORANGE, "del N3", 896),
        (1608, 38, INK, "*RMSD*", 782),
        (
            1848,
            22.4,
            PALE,
            "Datos: Sztain, Amaro y McCammon (2021), _J. Chem. Inf. Model._",
            540,
        ),
    ]
    return layer(chart() + "".join(level(*word) for word in words))


def live(frame: int) -> str:
    """The instant, both distances and the curves up to now."""
    run = protease()
    marks = [level(875, 40.7, INK, f"{comma(frame * STEP * EVERY, 1)} ns", 82, "left")]
    for x, color, trace in ((689, INK, run.protein), (896, ORANGE, run.ligand)):
        marks.append(level(1187, 54, color, f"{comma(trace[frame], 2)}#h(0.17em)Å", x))
    for color, line in traces().items():
        if frame:
            marks.append(curve(line[: frame + 1], color, 2.7))
        marks.append(circle(line[frame], 5.5, f'fill: rgb("{color}")'))
    return "".join(marks)


def paint(frame: int) -> np.ndarray:
    page = np.full((1920, 1080, 3), 255.0)
    for name, (left, top, right, bottom) in BOXES.items():
        with Image.open(SHOTS / name / f"{frame:04d}.png") as image:
            shot = np.asarray(image.convert("RGBA"))
        typeset.stamp(page[top:bottom, left:right], shot, 1)
    typeset.stamp(page, still(), 1)
    typeset.stamp(page, layer(live(frame)), 1)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("protease", reel, __doc__, FRAMES / FPS)

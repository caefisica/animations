"""A copper ball adrift in liquid argon, and the path it leaves."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, film, typeset
from animations.film import INK
from animations.marks import rule, smooth
from animations.tracer_sim import FRAMES
from animations.typeset import level
from animations.video import FPS, paint_all

SHOTS = Path("media/tracer-shots")
OPENS, CLOSES = 7, 18  # frames
TITLED = range(9, 21)
CRF = 25  # every atom moves in every frame, and 18 makes 64 MB


@lru_cache(maxsize=1)
def title() -> np.ndarray:
    return typeset.layer(
        level(73, 55.5, INK, "*Liquid Argon*", 58, "left")
        + rule(58, 101, 445, 101, INK, 1.5)
        + level(153, 55.5, INK, "*Argón líquido*", 58, "left")
    )


def paint(frame: int) -> np.ndarray:
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        page = np.asarray(image.convert("RGB"), float).copy()
    if opacity := smooth((frame - TITLED.start) / len(TITLED)):
        typeset.stamp(page, title(), opacity)
    seen = smooth(min((frame + 1) / OPENS, (FRAMES - 1 - frame) / CLOSES))
    page += (1 - seen) * (canvas.PAPER - page)
    return np.rint(page).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("tracer", reel, __doc__, FRAMES / FPS, CRF)

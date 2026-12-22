"""Water freezing between two ice crystals, molecule by molecule."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.marks import smooth
from animations.typeset import level
from animations.video import FPS, paint_all

SHOTS = Path("media/ice-shots")
FRAMES = 960
OPENS, CLOSES = 24, 29  # frames
TITLED = range(16, 37)
SHADE, SHADED = 0.38, 400  # darkest at the top, and how far down it reaches
CRF = 25  # every molecule moves in every frame


@lru_cache(maxsize=1)
def title() -> np.ndarray:
    return typeset.layer(
        '#set text(font: "Inter", weight: "light")\n'
        + level(150, 69.8, "#FFFFFF", "Hielo creciendo", 65, "left")
        + level(
            199,
            31,
            "#D9E5EE",
            "dinámica molecular · agua TIP4P/Ice a 250 K",
            68,
            "left",
        )
    )


@lru_cache(maxsize=1)
def shade() -> np.ndarray:
    down = np.clip(1 - np.arange(1920) / SHADED, 0, 1)
    return (1 - SHADE * down**1.5)[:, None, None]


def paint(frame: int) -> np.ndarray:
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        page = np.asarray(image.convert("RGB"), float) * shade()
    if opacity := smooth((frame - TITLED.start) / len(TITLED)):
        typeset.stamp(page, title(), opacity)
    seen = np.clip(min((frame + 1) / OPENS, (FRAMES - 1 - frame) / CLOSES), 0, 1)
    return np.rint(page * seen).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("ice-film", reel, __doc__, FRAMES / FPS, CRF)

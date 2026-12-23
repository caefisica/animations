"""Cytosolic phospholipase A2 under a membrane of the reticulum, for 500 ns."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.lipase_data import BOXES, SHOTS
from animations.typeset import layer, level
from animations.video import FPS, paint_all

FRAMES = 500  # one for each ns of the run
INK, GREY, PALE = "#141414", "#858585", "#ABABAB"


@lru_cache(maxsize=1)
def still() -> np.ndarray:
    """The words that stay the same in every frame."""
    title = "cPLA#sub[2] en una membrana del retículo endoplasmático"
    credit = "Datos: Braza, Dennis y Amaro (2025), _J. Phys. Chem. Lett._"
    note = "La membrana y el calcio se dibujan donde estaban al inicio."
    words = [
        (78, 44.6, INK, title, 540),
        (1768, 27.3, GREY, "dominio C2", 297),
        (1768, 27.3, GREY, "el sitio del calcio", 783),
        (1848, 22.4, PALE, credit, 540),
        (1882, 22.4, PALE, note, 540),
    ]
    return layer("".join(level(*word) for word in words))


def paint(frame: int) -> np.ndarray:
    page = np.full((1920, 1080, 3), 255.0)
    for name, (left, top, right, bottom) in BOXES.items():
        with Image.open(SHOTS / name / f"{frame:04d}.png") as image:
            shot = np.asarray(image.convert("RGBA"))
        typeset.stamp(page[top:bottom, left:right], shot, 1)
    typeset.stamp(page, still(), 1)
    typeset.stamp(page, layer(level(875, 40.7, INK, f"{frame} ns", 82, "left")), 1)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("lipase", reel, __doc__, FRAMES / FPS)

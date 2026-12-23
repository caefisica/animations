"""A cube of salt coming apart in water, in the dark."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.helix import far, glow
from animations.typeset import level
from animations.video import FPS, paint_all

SHOTS = Path("media/salt-shots")
FRAMES = 300
MIDST, RIM = np.array([24, 33, 57.0]), np.array([3, 7, 17.0])
SPECKS, SPECK = 110, 13  # how many, and their radius in px
PALE = np.array([190, 194, 204.0])
CRF = 22


@lru_cache(maxsize=1)
def title() -> np.ndarray:
    return typeset.layer(
        '#set text(font: "Inter", weight: "light")\n'
        + level(150, 62, "#FFFFFF", "La sal se disuelve", 65, "left")
        + level(
            205,
            31,
            "#D5DCEA",
            "dinámica molecular · NaCl en agua SPC/E a 300 K · 6 ns",
            68,
            "left",
        )
    )


@lru_cache(maxsize=1)
def specks() -> np.ndarray:
    """How much the blurred dust on the glass covers, from 0 to 1."""
    rng = np.random.default_rng(3)
    down, right = np.mgrid[:1920, :1080]
    cover = np.zeros((1920, 1080, 1))
    for _ in range(SPECKS):
        x, y = rng.uniform((0, 280), (1080, 1920))
        if np.hypot(x - 540, y - 960) < 330:
            continue
        edge = np.clip((SPECK + 3 - np.hypot(right - x, down - y)) / 7, 0, 1)
        seen = rng.uniform(0.25, 0.75) * edge * edge * (3 - 2 * edge)
        cover = np.maximum(cover, seen[..., None])
    return cover


def paint(frame: int) -> np.ndarray:
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        shot = np.asarray(image.convert("RGBA"), float)
    page = MIDST + far() * (RIM - MIDST)
    page += shot[..., 3:] / 255 * (shot[..., :3] - page)
    page = 255 - (255 - page) * (1 - glow(shot) / 255)
    page += specks() * (PALE - page)
    typeset.stamp(page, title(), 1)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("salt-film", reel, __doc__, FRAMES / FPS, CRF)

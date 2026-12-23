"""The membrane of a neuron, with a potassium channel, moving at 37 °C."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.membrane_data import FRAMES
from animations.typeset import level
from animations.video import FPS, paint_all

SHOTS = Path("media/membrane-shots")
MIDST, RIM = np.array([150, 158, 163.0]), np.array([78, 99, 112.0])


@lru_cache(maxsize=1)
def title() -> np.ndarray:
    return typeset.layer(
        '#set text(font: "Inter", weight: "light")\n'
        + level(150, 66, "#1E2329", "Membrana neuronal", 65, "left")
        + level(
            205,
            31,
            "#2B3239",
            "canal TRAAK en lípido POPC · dinámica molecular a 310 K",
            68,
            "left",
        )
    )


@lru_cache(maxsize=1)
def wall() -> np.ndarray:
    down, right = np.mgrid[:1920, :1080]
    away = np.hypot((right - 540) / 900, (down - 620) / 1350)[..., None]
    return MIDST + np.clip(away, 0, 1) ** 1.6 * (RIM - MIDST)


def paint(frame: int) -> np.ndarray:
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        shot = np.asarray(image.convert("RGBA"), float)
    page = wall() + shot[..., 3:] / 255 * (shot[..., :3] - wall())
    typeset.stamp(page, title(), 1)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("membrane", reel, __doc__, FRAMES / FPS, crf=21)

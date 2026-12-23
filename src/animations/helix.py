"""A hybrid of RNA and DNA turning beside a DNA duplex."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from animations import film, typeset
from animations.typeset import level
from animations.video import FPS, paint_all

SHOTS = Path("media/helix-shots")
FRAMES = 300
TOP = 470  # row of the page where the square shots start
MIDST, RIM = np.array([43, 29, 54.0]), np.array([7, 5, 18.0])
COLD = np.array([31, 33, 58.0])  # the middle from the side of the cold light
GLOW = 0.36
DOTS, DOT, GREY = 58, 12, np.array([176, 160, 180.0])  # how many, radius in px


@lru_cache(maxsize=1)
def title() -> np.ndarray:
    return typeset.layer(
        '#set text(font: "Inter", weight: "light")\n'
        + level(150, 62, "#FFFFFF", "Híbrido de ARN y ADN", 65, "left")
        + level(
            205,
            31,
            "#D9D3E2",
            "junto a un dúplex de ADN · estructuras 1FIX y 1D23",
            68,
            "left",
        )
    )


@lru_cache(maxsize=1)
def far() -> np.ndarray:
    """0 in the middle of the page and 1 at its corners."""
    down, right = np.mgrid[:1920, :1080]
    away = np.hypot((right - 540) / 760, (down - TOP - 540) / 1050)
    return np.clip(away, 0, 1)[..., None] ** 1.5


def angle(frame: int) -> float:
    """Angle of the eye, as in `animations.helix_shots.around`."""
    time = frame / FRAMES
    return 2 * np.pi * time * time * (3 - 2 * time)


@lru_cache(maxsize=1)
def dust() -> tuple[np.ndarray, np.ndarray]:
    """Where the dots float, in px about the middle, and the phase of their sway."""
    rng = np.random.default_rng(7)
    turn, away = (
        rng.uniform(0, 2 * np.pi, DOTS),
        700 * np.sqrt(rng.uniform(0.1, 1, DOTS)),
    )
    places = np.stack(
        [away * np.cos(turn), away * np.sin(turn), rng.uniform(-980, 980, DOTS)], -1
    )
    return places, rng.uniform(0, 2 * np.pi, (DOTS, 3))


def dots(page: np.ndarray, frame: int, front: bool) -> None:
    """Blurred specks that sway once while the eye goes around."""
    places, phase = dust()
    sway = places + 45 * np.sin(2 * np.pi * frame / FRAMES + phase)
    cos, sin = np.cos(angle(frame)), np.sin(angle(frame))
    x = 540 + cos * sway[:, 0] + sin * sway[:, 1]
    near = sin * sway[:, 0] - cos * sway[:, 1]
    y = TOP + 540 - sway[:, 2]
    for right, down in zip(x[(near > 0) == front], y[(near > 0) == front], strict=True):
        left, top = int(right) - 20, int(down) - 20
        rows = slice(max(top, 0), min(top + 41, 1920))
        columns = slice(max(left, 0), min(left + 41, 1080))
        if rows.start >= rows.stop or columns.start >= columns.stop:
            continue
        v, h = np.mgrid[rows, columns]
        seen = np.clip((DOT + 4 - np.hypot(h - right, v - down)) / 8, 0, 1)
        seen = (0.62 * seen * seen * (3 - 2 * seen))[..., None]
        page[rows, columns] += seen * (GREY - page[rows, columns])


def glow(shot: np.ndarray) -> np.ndarray:
    """Light that spills from the bright atoms, over the whole page.

    `shot` is as wide as the page and in the middle of it if it is less tall.
    """
    whole = np.zeros((1920, 1080, 3), np.uint8)
    top = TOP if len(shot) < len(whole) else 0
    whole[top : top + len(shot)] = shot[..., :3] * (shot[..., 3:] / 255)
    small = Image.fromarray(whole).resize((270, 480), Image.Resampling.BOX)
    near, wide = (small.filter(ImageFilter.GaussianBlur(r)) for r in (3, 11))
    spill = Image.blend(near, wide, 0.55).resize((1080, 1920), Image.Resampling.BICUBIC)
    return GLOW * np.asarray(spill, float)


def paint(frame: int) -> np.ndarray:
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        shot = np.asarray(image.convert("RGBA"), float)
    behind = (1 - np.cos(angle(frame))) / 2
    page = MIDST + behind * (COLD - MIDST)
    page = page + far() * (RIM - page)
    dots(page, frame, front=False)
    window = page[TOP : TOP + 1080]
    window += shot[..., 3:] / 255 * (shot[..., :3] - window)
    page = 255 - (255 - page) * (1 - glow(shot) / 255)
    dots(page, frame, front=True)
    typeset.stamp(page, title(), 1)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("helix", reel, __doc__, FRAMES / FPS, crf=20)

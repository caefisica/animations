"""The page furniture the attractor reels share: palette, text, speed bar, trail."""

from collections.abc import Callable

import numpy as np
from manim import ManimColor, Rectangle, Typst, VGroup, VMobject

TITLE = ManimColor("#1A0F4D")
TEXT = ManimColor("#2A2255")
SOFT = ManimColor("#8E87AC")
CITE = ManimColor("#7F79A0")

# The speed scale, sampled from the reference bar, dark to light.
SCALE = [
    "#2B106C", "#4D157E", "#6F1390", "#921687", "#B51D7A",
    "#CE2F65", "#E4454B", "#F6602F", "#FA861E", "#FCAD26", "#F9D542",
]  # fmt: skip


def scale_color(share: float) -> ManimColor:
    position = float(np.clip(share, 0, 1)) * (len(SCALE) - 1)
    low = int(min(position, len(SCALE) - 2))
    return ManimColor(SCALE[low]).interpolate(ManimColor(SCALE[low + 1]), position - low)


def text(markup: str, color, width: float, x: float, y: float) -> Typst:
    return Typst(markup, color=color, font_size=40).scale_to_fit_width(width).move_to([x, y, 0])


def equations(lines: list[str], ys: tuple[float, ...], width: float) -> list[Typst]:
    """Display lines set one by one at the given heights, with one common scale."""
    mobs = [Typst(f"$ {math} $", color=TEXT, font_size=40) for math in lines]
    factor = width / max(mob.width for mob in mobs)
    return [mob.scale(factor).move_to([0, y, 0]) for mob, y in zip(mobs, ys)]


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def segments(
    points: np.ndarray,
    shares: np.ndarray,
    width: float,
    chunk: int,
    shade: Callable[[ManimColor], ManimColor] = lambda color: color,
) -> list[VMobject]:
    """The orbit cut into short strokes of one colour each. `shares` is the
    0..1 position of each point on the speed scale."""
    out = []
    for start in range(0, len(points) - 1, chunk):
        piece = points[start : start + chunk + 1]
        mob = VMobject()
        mob.set_points_as_corners([[x, y, 0] for x, y in piece])
        mob.set_stroke(shade(scale_color(shares[start : start + chunk].mean())), width=width)
        mob.set_fill(opacity=0)
        out.append(mob)
    return out


def bar(left: float, right: float, y: float, height: float) -> VGroup:
    slices = 60
    width = (right - left) / slices
    group = VGroup()
    for i in range(slices):
        group.add(
            Rectangle(
                width=width * 1.02,
                height=height,
                stroke_width=0,
                fill_color=scale_color((i + 0.5) / slices),
                fill_opacity=1,
            ).move_to([left + width * (i + 0.5), y, 0])
        )
    return group

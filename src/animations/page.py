"""Ink colours and text for the Manim reels."""

from manim import ManimColor, Typst

from animations import palette
from animations.palette import comma  # noqa: F401  (the scenes import it from here)

TITLE = ManimColor(palette.TITLE)
TEXT = ManimColor(palette.TEXT)
SOFT = ManimColor(palette.SOFT)


def text(markup: str, color, width: float, x: float, y: float) -> Typst:
    return Typst(markup, color=color, font_size=40).scale_to_fit_width(width).move_to([x, y, 0])

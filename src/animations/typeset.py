"""A page set with Typst in pixels of 1080x1920."""

import io
from pathlib import Path

import numpy as np
import typst
from PIL import Image

from animations import palette

FONTS = Path(__file__).parent / "fonts"

HEADER = (
    "#set page(width: 1080pt, height: 1920pt, margin: 0pt, fill: none)\n"
    '#set text(font: "New Computer Modern", lang: "es", hyphenate: false,\n'
    '  top-edge: "baseline", bottom-edge: "baseline")\n'
    '#show math.equation: set text(font: "New Computer Modern Math")\n'
)
SHIFT = {"left": 0, "center": 1000, "right": 2000}


def line(
    y: float, size: float, color: str, body: str, x: float = 540, align: str = "center"
) -> str:
    """One line of text aligned on x, with its baseline at y."""
    return (
        f"#place(top + left, dx: {x - SHIFT[align]}pt, dy: {y}pt, box(width: 2000pt, "
        f'align({align}, text(size: {size}pt, fill: rgb("{color}"))[{body}])))\n'
    )


def level(
    y: float, size: float, color: str, body: str, x: float = 540, align: str = "center"
) -> str:
    """Like `line`, for text with maths: a tall subscript cannot move its baseline."""
    strut = 2 * size
    return line(y - strut, size, color, f"#box(height: {strut}pt){body}", x, align)


def layer(body: str) -> np.ndarray:
    """The ink alone, as (1920, 1080, 4) bytes with straight alpha."""
    png = typst.compile(
        (HEADER + body).encode(), format="png", ppi=72, font_paths=[FONTS]
    )
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def formula(y: float, size: float, color: str, body: str, x: float = 540) -> str:
    """Display maths centred on (x, y)."""
    return (
        f"#place(top + left, dx: {x - 1000}pt, dy: {y - 300}pt, box(width: 2000pt, "
        f"height: 600pt, align(center + horizon, "
        f'text(size: {size}pt, fill: rgb("{color}"))[$ {body} $])))\n'
    )


def stamp(page: np.ndarray, ink: np.ndarray, opacity: float = 1) -> None:
    """Lay a layer over a float page, in place."""
    ink = ink.astype(page.dtype)
    page += opacity * ink[..., 3:] / 255 * (ink[..., :3] - page)


def draw(body: str) -> np.ndarray:
    """The page as (1920, 1080, 3) bytes."""
    paper = f'#set page(fill: rgb("{palette.PAPER}"))\n'
    return layer(paper + body)[..., :3]

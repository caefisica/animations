"""A page set with Typst in pixels of 1080x1920."""

import io

import numpy as np
import typst
from PIL import Image

from animations import palette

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


def layer(body: str) -> np.ndarray:
    """The ink alone, as (1920, 1080, 4) bytes with straight alpha."""
    png = typst.compile((HEADER + body).encode(), format="png", ppi=72)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def draw(body: str) -> np.ndarray:
    """The page as (1920, 1080, 3) bytes."""
    paper = f'#set page(fill: rgb("{palette.PAPER}"))\n'
    return layer(paper + body)[..., :3]

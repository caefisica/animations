"""A still page set with Typst in pixels of 1080x1920."""

import io

import numpy as np
import typst
from PIL import Image

from animations import palette

HEADER = (
    f'#set page(width: 1080pt, height: 1920pt, margin: 0pt, fill: rgb("{palette.PAPER}"))\n'
    '#set text(font: "New Computer Modern", lang: "es", hyphenate: false,\n'
    '  top-edge: "baseline", bottom-edge: "baseline")\n'
    '#show math.equation: set text(font: "New Computer Modern Math")\n'
)


def line(y: float, size: float, color: str, body: str, x: float = 540) -> str:
    """One line of text centred on x, with its baseline at y."""
    return (
        f"#place(top + left, dx: {x - 1000}pt, dy: {y}pt, box(width: 2000pt, "
        f'align(center, text(size: {size}pt, fill: rgb("{color}"))[{body}])))\n'
    )


def draw(body: str) -> np.ndarray:
    """The page as (1920, 1080, 3) bytes."""
    png = typst.compile((HEADER + body).encode(), format="png", ppi=72)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

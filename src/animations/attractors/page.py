"""The still page around the attractor, set with Typst in pixels of 1080x1920."""

import io
from dataclasses import dataclass

import numpy as np
import typst
from PIL import Image

from animations import palette
from animations.palette import comma

EQUATIONS = ((203, 43), (249.5, 43), (296, 43), (342.5, 41.5))  # baseline, size


@dataclass(frozen=True)
class Copy:
    title: str
    citation: str
    equations: tuple[str, ...]
    parameters: str


@dataclass(frozen=True)
class Numbers:
    slowest: float
    fastest: float
    exponent: float
    dimension: float
    contraction: float  # the sum of the three exponents


def line(y: float, size: float, color: str, body: str, x: float = 540) -> str:
    return (
        f"#place(top + left, dx: {x - 1000}pt, dy: {y}pt, box(width: 2000pt, "
        f'align(center, text(size: {size}pt, fill: rgb("{color}"))[{body}])))\n'
    )


def source(copy: Copy, numbers: Numbers) -> str:
    n = numbers
    parameters_y = EQUATIONS[len(copy.equations) - 1][0] + 51
    stops = ", ".join(f'rgb("{color}")' for color in palette.SCALE)
    return "".join(
        [
            f'#set page(width: 1080pt, height: 1920pt, margin: 0pt, fill: rgb("{palette.PAPER}"))\n',
            '#set text(font: "New Computer Modern", lang: "es", hyphenate: false,\n',
            '  top-edge: "baseline", bottom-edge: "baseline")\n',
            '#show math.equation: set text(font: "New Computer Modern Math")\n',
            line(78, 69, palette.TITLE, f"#scale(x: 95.2%, reflow: true)[*{copy.title}*]"),
            line(129, 33.4, palette.CITE, copy.citation),
            *(
                line(y, size, palette.TEXT, f"${math}$")
                for (y, size), math in zip(EQUATIONS, copy.equations)
            ),
            line(parameters_y, 33.2, palette.SOFT, f"${copy.parameters}$"),
            line(1426, 36, palette.TEXT, "$|bold(upright(dot(x)))|$", x=263),
            "#place(top + left, dx: 315pt, dy: 1416pt, rect(width: 450pt, height: 19pt, ",
            f"fill: gradient.linear({stops})))\n",
            line(1477, 28, palette.SOFT, comma(n.slowest, 2), x=315),
            line(1477, 28, palette.SOFT, comma(n.fastest, 1), x=765),
            line(
                1545,
                42.6,
                palette.TEXT,
                f'$lambda_1 = "{comma(n.exponent, 4)}"$#h(100pt)'
                f'$D_(K Y) = "{comma(n.dimension, 4)}"$',
            ),
            line(
                1600,
                34.3,
                palette.TEXT,
                f'$sum_i lambda_i = "{comma(n.contraction, 3)}" ='
                " chevron.l nabla#h(1pt)dot#h(1pt)f chevron.r$: el volumen se contrae",
            ),
            line(
                1673,
                27,
                palette.SOFT,
                "Runge-Kutta 4#h(32pt)·#h(24pt)exponentes por Benettin con Gram-Schmidt",
            ),
        ]
    )


def draw(copy: Copy, numbers: Numbers) -> np.ndarray:
    """The page as (1920, 1080, 3) bytes."""
    png = typst.compile(source(copy, numbers).encode(), format="png", ppi=72)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

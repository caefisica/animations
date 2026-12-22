"""Typst marks in page pixels, and the easing the reels share."""

import numpy as np

from animations import palette

RAMP = 0.5  # seconds a text takes to come or go


def smooth(x: float) -> float:
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def shown(
    second: float, start: float, stop: float = np.inf, ramp: float = RAMP
) -> float:
    """Opacity of something on the page from start to stop, both ramps inside."""
    return smooth(min(second - start, stop - second) / ramp)


def faded(color: str, opacity: float) -> str:
    return f"{color}{round(255 * opacity):02X}"


def curve(points: np.ndarray, color: str, width: float, dash: str = '"solid"') -> str:
    steps = ", ".join(f"curve.line(({x:.2f}pt, {y:.2f}pt))" for x, y in points[1:])
    x, y = points[0]
    return (
        f'#place(top + left, curve(stroke: (paint: rgb("{color}"), thickness: {width}pt, '
        f'join: "round", dash: {dash}), curve.move(({x:.2f}pt, {y:.2f}pt)), {steps}))\n'
    )


def area(points: np.ndarray, color: str) -> str:
    corners = ", ".join(f"({x:.2f}pt, {y:.2f}pt)" for x, y in points)
    return f'#place(top + left, polygon(fill: rgb("{color}"), {corners}))\n'


def rule(
    x0: float, y0: float, x1: float, y1: float, color: str, width: float = 1.6
) -> str:
    return curve(np.array([(x0, y0), (x1, y1)]), color, width)


def circle(at: np.ndarray, radius: float, style: str) -> str:
    x, y = np.asarray(at) - radius
    return f"#place(top + left, dx: {x:.2f}pt, dy: {y:.2f}pt, circle(radius: {radius}pt, {style}))\n"


def band(x0: float, y0: float, x1: float, y1: float, opacity: float) -> str:
    return (
        f"#place(top + left, dx: {x0}pt, dy: {y0}pt, rect(width: {x1 - x0}pt, "
        f'height: {y1 - y0}pt, fill: rgb("{faded(palette.PAPER, opacity)}")))\n'
    )

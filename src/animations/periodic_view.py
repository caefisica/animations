"""The row of ions, the potential under it and the charge of the waves above."""

from itertools import pairwise

import numpy as np

from animations import periodic_sim
from animations.canvas import Camera, Canvas, between, zoom

IONS = range(-2, 3)
ION, ION_RADIUS = np.array([128, 128, 128]), 0.187
LINE, LINE_RADIUS = np.array([84, 84, 84]), 0.017
WELL = np.array([75, 42, 134])
WAVE_RADIUS = 0.022
RED, BLUE = np.array([160, 42, 32]), np.array([31, 78, 158])
ALONG = np.linspace(-2.5, 2.5, 241)
DENSITIES = [periodic_sim.edge_density(ALONG, band) for band in (0, 1)]
HEIGHT = 0.365  # of a density of one
FLOORS = {"free": 0.335, "first": 0.315, "second": 0.349}
WELLS_COME = 4.3, 5.65
FLATTENS = 29.98, 30.68


def camera(second: float) -> Camera:
    angle = np.radians(16 + 10.06 * np.sin(2 * np.pi * second / 52.27 - 3.153))
    away = between(second, 10.65, 11.65) - between(second, 29.48, 29.98)
    away += between(second, 35.98, 36.98)
    return Camera(angle, *zoom(180.1, 90, away), np.radians(14))


def wells(x: np.ndarray | float, grown: float = 1) -> np.ndarray | float:
    return -0.6485 + 2.181 * grown * periodic_sim.potential(x)


def drawn(second: float, start: float, stop: float) -> np.ndarray:
    """The part of the row a line has reached, drawn from left to right."""
    reach = -2.5 + 5 * between(second, start, stop)
    return np.append(ALONG[reach > ALONG], reach)


def tube(
    canvas: Canvas, x: np.ndarray, up: np.ndarray, radius: float, colour: np.ndarray
) -> None:
    points = canvas.camera.view(np.column_stack([x, np.zeros_like(x), up]))
    for start, stop in pairwise(points):
        canvas.rod(start, stop, radius, colour)
    for point in points:
        canvas.ball(point, radius, colour)


def labels(second: float) -> list[tuple[str, np.ndarray, float]]:
    """Name of each line, where its middle goes on the page, and how grown it is."""
    view = camera(second)
    free = between(second, 0.55, 1.1) * (1 - between(second, *FLATTENS))
    return [
        ("free", view.page((-2.5, 0, 0.95)), free),
        (
            "wells",
            view.page((-2.5, 0, wells(-2.5) - 0.45)),
            between(second, *WELLS_COME),
        ),
    ]


def row(second: float) -> np.ndarray:
    canvas = Canvas(camera(second), 0.85)
    if grown := between(second, 3.27, 4.97):
        for x in IONS:
            canvas.ball(canvas.camera.view((x, 0, 0)), grown * ION_RADIUS, ION)
    if second < 30.68:
        x = drawn(second, -0.2, 2)
        left = 1 - between(second, *FLATTENS)
        up = np.full_like(x, FLOORS["free"] + HEIGHT * left)
        tube(canvas, x, up, LINE_RADIUS, LINE)
    if second > 4.32:
        x = drawn(second, *WELLS_COME)
        tube(canvas, x, wells(x, between(second, *WELLS_COME)), LINE_RADIUS, WELL)
    for density, floor, colour, start, stop in (
        (DENSITIES[0], FLOORS["first"], RED, 30.82, 32.15),
        (DENSITIES[1], FLOORS["second"], BLUE, 32.65, 34),
    ):
        if grown := between(second, start, stop):
            radius = WAVE_RADIUS * between(second, start, start + 0.2)
            tube(canvas, ALONG, floor + HEIGHT * grown * density, radius, colour)
    return canvas.strip()

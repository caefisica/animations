"""The metal bar in a magnetic field: x along the current, y across it, z up."""

import numpy as np

from animations.canvas import Camera, Canvas, between, zoom

ELEVATION = np.radians(32)
HALF_BAR = np.array([3.0, 1.5, 0.5])
REACH = 2.8

RED, BLUE = np.array([170, 34, 22]), np.array([28, 78, 168])
PALE_RED, PALE_BLUE = np.array([226, 178, 174]), np.array([170, 190, 222])
CARRIER_RADIUS, TRAIL_RADIUS, TRAIL_FRAMES = 0.11, 0.025, 6
EDGE, EDGE_RADIUS = np.array([150, 150, 152]), 0.021
CHARGE_RADIUS = 0.095
CURRENT, MAGNET = np.array([42, 42, 42]), np.array([92, 36, 135])
MAGNET_AT = np.array([2.5, -2.15])

SWAP = 31.95  # electrons give way to holes
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
SIDES = [
    (a * HALF_BAR, b * HALF_BAR)
    for i, a in enumerate(CORNERS)
    for b in CORNERS[i + 1 :]
    if np.abs(a - b).sum() == 2
]


def camera(second: float) -> Camera:
    out = between(second, 12, 13) - between(second, 30, 30.7)
    out += between(second, 34.67, 35.65)
    angle = np.radians(28 - 4.1 * np.sin(2 * np.pi * second / 45))
    return Camera(angle, *zoom(134.8, 67.7, out), ELEVATION)


def carriers_grown(second: float) -> float:
    if second < SWAP:
        return between(second, 0, 0.47) - between(second, 31.4, 31.85)
    return between(second, SWAP, 32.75)


def current_grown(second: float) -> float:
    if second < SWAP:
        return between(second, 0, 0.47) - between(second, 31.6, 31.7)
    return between(second, 32.2, 32.7)


def magnet_grown(second: float) -> float:
    return between(second, 4.9, 6.0)


def bar(second: float, recent: np.ndarray, charged: float) -> np.ndarray:
    """`recent` is (frames, carriers, 3), the last one now; `charged` runs 0 to 1."""
    at = camera(second)
    canvas = Canvas(at, REACH)
    holes = second >= SWAP
    for start, stop in SIDES:
        canvas.rod(*at.view([start, stop]), EDGE_RADIUS, EDGE)
    size = carriers_grown(second)
    trail = size * TRAIL_RADIUS if size > 0.5 else 0
    body, tail = (BLUE, PALE_BLUE) if holes else (RED, PALE_RED)
    canvas.swarm(recent, size * CARRIER_RADIUS, body, trail, tail)
    # Both kinds are pushed to the back, so the sign of each edge follows the carrier.
    front = RED if holes else BLUE
    for x in np.linspace(-2.7, 2.7, 12):
        for y, colour in ((1.68, body), (-1.68, front)):
            canvas.ball(at.view([x, y, 0.6]), charged * CHARGE_RADIUS, colour)
    if (grown := current_grown(second)) > 0.05:
        way = -1 if holes else 1
        tail_x, tip = -1.25 * way, (-1.25 + 2.5 * grown) * way
        ends = at.view([[tail_x, 0, 1.6], [tip, 0, 1.6]])
        canvas.arrow(*ends, 0.045, (0.4 * grown, 0.13 * grown), CURRENT)
    if (grown := magnet_grown(second)) > 0.05:
        ends = at.view([[*MAGNET_AT, -0.5], [*MAGNET_AT, -0.5 + 2.15 * grown]])
        canvas.arrow(*ends, 0.07, (0.6 * grown, 0.18 * grown), MAGNET)
    return canvas.strip()


def magnet_label(second: float) -> np.ndarray:
    """Page position of the name of the field, over the tip of its arrow."""
    return camera(second).page([*MAGNET_AT, -0.09 + 2.15 * magnet_grown(second)])

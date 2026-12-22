"""The Brillouin zone filled with a sample of the wave vectors of the mesh."""

import numpy as np

from animations.bands_sim import PRIMITIVE, cell_mesh, fold
from animations.bands_view import CORNERS, EDGE, EDGE_RADIUS, EDGES
from animations.canvas import OUTLINE, Camera, Canvas, between, zoom

MESH, SHOWN = 14, 600
BALL_RADIUS = 0.025
SHARES = [0, 0.5, 0.74, 0.95]  # of the way to a corner of the zone
TINTS = np.array([(200, 62, 46), (132, 42, 44), (74, 46, 92), (46, 70, 154)])
FRONT = [2, 2.2, 2.73, 3.27, 4.33, 5], [0, 0.2, 0.43, 0.6, 0.88, 1.16]
FARTHEST = np.linalg.norm(CORNERS[0])


def sample() -> np.ndarray:
    """Points of the mesh folded into the zone, from the centre outwards."""
    waves = fold(cell_mesh(MESH) @ PRIMITIVE)
    waves = np.random.default_rng(3).choice(waves, SHOWN, replace=False)
    return waves[np.linalg.norm(waves, axis=1).argsort()]


WAVES = sample()
LENGTHS = np.linalg.norm(WAVES, axis=1)
COLOURS = np.stack(
    [np.interp(LENGTHS / FARTHEST, SHARES, part) for part in TINTS.T], axis=1
)


def camera(second: float) -> Camera:
    angle = np.radians(61.9 - 3 * second)
    away = between(second, 10, 10.97)
    return Camera(angle, *zoom(350, 178.5, away), np.radians(20))


def picture(second: float) -> np.ndarray:
    view = camera(second)
    canvas = Canvas(view, 1.118)
    grown = between(second, 0.2, 0.8)
    colour = OUTLINE + grown * (EDGE - OUTLINE)
    radius = between(second, 0, 0.4) * canvas.outline
    radius += grown * (EDGE_RADIUS - radius)
    if radius > 0:
        for edge in EDGES:
            canvas.rod(*view.view(np.array(edge)), radius, colour, outlined=False)
        for corner in view.view(CORNERS):
            canvas.ball(corner, radius, colour)
    front = np.interp(second, *FRONT)
    sizes = np.clip((front - LENGTHS) / 0.03, 0, 1)
    for place, size, tint in zip(view.view(WAVES), sizes, COLOURS, strict=True):
        canvas.ball(place, size * BALL_RADIUS, tint)
    return canvas.strip()

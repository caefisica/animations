"""Allowed states of k-space, in spacings of their grid. Points are (n_z, n_x, n_y)."""

from itertools import pairwise

import numpy as np

from animations.canvas import OUTLINE, Camera, Canvas

ELEVATION = np.radians(21.5)
AXIS = np.array([96, 96, 98])
EMPTY, EMPTY_RADIUS = np.array([180, 180, 181]), 0.108
FULL, FULL_RADIUS = np.array([170, 34, 22]), 0.215
RING, RING_RADIUS = np.array([125, 36, 30]), 0.045


def grid(reach: int) -> np.ndarray:
    """The integer points no further than `reach` from the origin."""
    side = np.arange(-reach, reach + 1)
    points = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)
    return points[np.linalg.norm(points, axis=1) <= reach]


def axes(canvas: Canvas, back: float, tip: float) -> None:
    for axis in np.eye(3):
        ends = canvas.camera.view(np.outer([back, tip], axis))
        canvas.arrow(*ends, 0.064, (0.46, 0.17), AXIS)


def names(camera: Camera, reach: float) -> dict[str, np.ndarray]:
    """Page position of each axis name, past the tip of its arrow."""
    return {
        name: camera.page(axis * reach)
        for name, axis in zip("zxy", np.eye(3), strict=True)
    }


def state(canvas: Canvas, centre: np.ndarray, size: float, filled: float) -> None:
    """One state, from an empty grey ball to a full red one."""
    radius = size * EMPTY_RADIUS + filled * (FULL_RADIUS - EMPTY_RADIUS)
    canvas.ball(centre, radius, EMPTY + filled * (FULL - EMPTY))


def rings(
    canvas: Canvas,
    reach: float,
    grown: float,
    colour: np.ndarray = RING,
    thick: float = RING_RADIUS,
) -> None:
    """Three great circles of a sphere. They start as thin as an outline."""
    if grown <= 0:
        return
    colour = OUTLINE + grown * (colour - OUTLINE)
    radius = grown * thick + (1 - grown) * canvas.outline
    angles = np.linspace(0, 2 * np.pi, 97)
    circle = np.stack([np.cos(angles), np.sin(angles), np.zeros(97)], axis=-1)
    for shift in range(3):
        for start, stop in pairwise(
            canvas.camera.view(np.roll(reach * circle, shift, axis=1))
        ):
            canvas.rod(start, stop, radius, colour, outlined=False)

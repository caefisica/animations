"""The Lorenz system and the reel's view of it."""

import numpy as np

from animations import chaos
from animations.chaos import kaplan_yorke  # noqa: F401  (the scene's public name)

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

# The reel looks at the attractor along a fixed direction: screen right is
# (RIGHT . state) and screen up is (UP . state). The bounds are the extent of a
# 2000-unit orbit in that view and the page box is where the reel puts them.
RIGHT = np.array([-0.7226, -0.0076, 0.6912])
UP = np.array([0.2196, -0.9507, 0.2190])
VIEW_X = (-0.81, 44.64)
VIEW_Y = (-16.16, 26.87)
PAGE_X = (-2.66, 3.04)
PAGE_Y = (-2.43, 3.36)


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def jacobian(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array(
        [[-SIGMA, SIGMA, 0.0], [RHO - z, -1.0, -x], [y, x, -BETA]]
    )


def settle(start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    return chaos.settle(flow, start, duration, dt)


def orbit(start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    return chaos.orbit(flow, start, steps, dt)


def speed(points: np.ndarray) -> np.ndarray:
    return chaos.speed(flow, points)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)


def page(points: np.ndarray) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    right = points @ RIGHT
    up = points @ UP
    x = PAGE_X[0] + (right - VIEW_X[0]) / (VIEW_X[1] - VIEW_X[0]) * (PAGE_X[1] - PAGE_X[0])
    y = PAGE_Y[1] - (VIEW_Y[1] - up) / (VIEW_Y[1] - VIEW_Y[0]) * (PAGE_Y[1] - PAGE_Y[0])
    return np.column_stack([x, y])

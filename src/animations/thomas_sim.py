"""Thomas' cyclically symmetric attractor and the reel's view of it."""

import numpy as np

from animations import chaos

B = 0.1998

# Camera angles fitted to the reel (rotation about z, then x, then the screen
# axis). The first two rows of the rotation are screen right and screen up.
_AZIMUTH, _ELEVATION, _ROLL = np.radians([110.0, 10.0, 250.0])


def _rotation() -> np.ndarray:
    ca, sa = np.cos(_AZIMUTH), np.sin(_AZIMUTH)
    ce, se = np.cos(_ELEVATION), np.sin(_ELEVATION)
    cr, sr = np.cos(_ROLL), np.sin(_ROLL)
    about_z = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    about_x = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    about_screen = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return about_screen @ about_x @ about_z


VIEW = _rotation()[:2]
# Extent of a 60000-unit orbit in this view, and where the page puts its centre.
VIEW_X = (-1.44, 4.05)
VIEW_Y = (-1.19, 4.00)
PAGE_CENTER = (-0.125, 0.34)
PAGE_SCALE = 1.16  # scene units per state unit


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([np.sin(y) - B * x, np.sin(z) - B * y, np.sin(x) - B * z])


def jacobian(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array(
        [[-B, np.cos(y), 0.0], [0.0, -B, np.cos(z)], [np.cos(x), 0.0, -B]]
    )


def settle(start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    return chaos.settle(flow, start, duration, dt)


def orbit(start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    return chaos.orbit(flow, start, steps, dt)


def speed(points: np.ndarray) -> np.ndarray:
    return chaos.speed(flow, points)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every, warmup=400.0)


def page(points: np.ndarray) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    view = points @ VIEW.T
    center = ((VIEW_X[0] + VIEW_X[1]) / 2, (VIEW_Y[0] + VIEW_Y[1]) / 2)
    x = PAGE_CENTER[0] + (view[:, 0] - center[0]) * PAGE_SCALE
    y = PAGE_CENTER[1] + (view[:, 1] - center[1]) * PAGE_SCALE
    return np.column_stack([x, y])

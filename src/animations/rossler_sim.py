"""Rössler's attractor and the reel's view of it."""

import numpy as np

from animations import chaos

A = 0.2
B = 0.2
C = 5.7

# Camera angles fitted to the reel's last frames (rotation about z, then x,
# then the screen axis). The first two rows of the rotation are screen right
# and screen up.
_AZIMUTH, _ELEVATION, _ROLL = np.radians([-157.65, 62.38, 139.72])

PAGE_ORIGIN = (-1.469, -0.7225)  # where the state origin lands, in scene units
PAGE_SCALE = 0.24875  # scene units per state unit


def _rotation() -> np.ndarray:
    ca, sa = np.cos(_AZIMUTH), np.sin(_AZIMUTH)
    ce, se = np.cos(_ELEVATION), np.sin(_ELEVATION)
    cr, sr = np.cos(_ROLL), np.sin(_ROLL)
    about_z = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    about_x = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    about_screen = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return about_screen @ about_x @ about_z


VIEW = _rotation()[:2]


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([-y - z, x + A * y, B + z * (x - C)])


def jacobian(state: np.ndarray) -> np.ndarray:
    x, _, z = state
    return np.array([[0.0, -1.0, -1.0], [1.0, A, 0.0], [z, 0.0, x - C]])


def divergence(points: np.ndarray) -> float:
    """Mean of the Jacobian trace A + x - C along an orbit."""
    return float(np.mean(A + points[:, 0] - C))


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
    view = points @ VIEW.T * PAGE_SCALE
    return view + np.array(PAGE_ORIGIN)

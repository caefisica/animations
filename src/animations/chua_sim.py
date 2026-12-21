"""Chua's double-scroll attractor and the reel's view of it."""

import numpy as np

from animations import chaos

ALPHA = 15.6
BETA = 28.0
M0 = -8 / 7
M1 = -5 / 7


def nonlinearity(x):
    return M1 * x + 0.5 * (M0 - M1) * (np.abs(x + 1) - np.abs(x - 1))


def slope(x):
    """Derivative of g: M0 inside |x| < 1, M1 outside."""
    return np.where(np.abs(x) < 1, M0, M1)


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([ALPHA * (y - x - nonlinearity(x)), x - y + z, -BETA * y])


def jacobian(state: np.ndarray) -> np.ndarray:
    g = float(slope(state[0]))
    return np.array(
        [[-ALPHA * (1 + g), ALPHA, 0.0], [1.0, -1.0, 1.0], [0.0, -BETA, 0.0]]
    )


def divergence(points: np.ndarray) -> float:
    """Mean of the Jacobian trace -alpha (1 + g') - 1 along an orbit."""
    return float(np.mean(-ALPHA * (1 + slope(points[:, 0])) - 1))


def settle(start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    return chaos.settle(flow, start, duration, dt)


def orbit(start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    return chaos.orbit(flow, start, steps, dt)


def speed(points: np.ndarray) -> np.ndarray:
    return chaos.speed(flow, points)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)


# The view is fixed. Angles in degrees (see chaos.rotation), scene units per
# state unit, and where the state origin lands. Fitted to the last frame's
# silhouette (mean distance 2.5 px at 720 px wide).
POSE = (314.74, 79.91, 1.40, 0.994, 0.0055, 0.436)
VIEW = chaos.rotation(*POSE[:3])[:2]


def page(points: np.ndarray) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    return points @ VIEW.T * POSE[3] + np.array(POSE[4:])

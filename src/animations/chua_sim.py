"""Chua's double-scroll attractor."""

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


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)

"""Rössler's attractor."""

import numpy as np

from animations import chaos

A = 0.2
B = 0.2
C = 5.7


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


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)

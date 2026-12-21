"""Sprott's simplest chaotic flow, the jerk equation x''' = -A x'' + x'^2 - x."""

import numpy as np

from animations import chaos

A = 2.017


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([y, z, -A * z + y * y - x])


def jacobian(state: np.ndarray) -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 2.0 * state[1], -A]])


def divergence() -> float:
    """The trace is -A at every point, so the volume contracts at a fixed rate."""
    return -A


def settle(start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    return chaos.settle(flow, start, duration, dt)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)

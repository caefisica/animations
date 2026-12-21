"""The Lorenz system."""

import numpy as np

from animations import chaos

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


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


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)

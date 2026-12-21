"""Thomas' cyclically symmetric attractor."""

import numpy as np

from animations import chaos

B = 0.1998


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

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


def orbit(start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    return chaos.orbit(flow, start, steps, dt)


def speed(points: np.ndarray) -> np.ndarray:
    return chaos.speed(flow, points)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    return chaos.lyapunov(flow, jacobian, start, duration, dt, every)


# The camera zooms out and turns during the reel. A pose is the angles in
# degrees (see chaos.rotation), the scene units per state unit, and where the
# state origin lands. The early pose extends the fits of seconds 3 to 7 back to
# the start; the late one is the fit near the end. Between them it moves linearly.
EARLY = (122.5, 82.0, 203.4, 1.2725, -3.5, 0.425)
LATE = (117.2, 83.0, 230.4, 0.8775, -1.875, 1.375)
LATE_AT = 7.4 / 8.0


def pose(share: float) -> np.ndarray:
    mix = min(max(share / LATE_AT, 0.0), 1.0)
    return np.array(EARLY) * (1 - mix) + np.array(LATE) * mix


def view(share: float) -> np.ndarray:
    """The 2 by 3 projection at a share of the reel."""
    return chaos.rotation(*pose(share)[:3])[:2]


def page(points: np.ndarray, share: float = 1.0) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    _, _, _, scale, ox, oy = pose(share)
    return points @ view(share).T * scale + np.array([ox, oy])

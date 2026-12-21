"""Rössler's attractor and the reel's view of it."""

import numpy as np

from animations import chaos

A = 0.2
B = 0.2
C = 5.7

# The camera turns during the reel. A pose is the angles in degrees (rotation
# about z, then x, then the screen axis), the scene units per state unit, and
# where the state origin lands. The first two rows of the rotation are screen
# right and screen up. The early pose is fitted to the first second and the
# late one to the last frames; between them the pose moves linearly.
EARLY = (170.0, 56.0, -155.0, 0.2375, 0.69, -1.075)
LATE = (202.35, 62.38, -220.28, 0.24875, -1.469, -0.7225)
LATE_AT = 7.4 / 8.0  # share of the reel at which the camera reaches LATE


def _rotation(az: float, el: float, roll: float) -> np.ndarray:
    az, el, roll = np.radians([az, el, roll])
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    cr, sr = np.cos(roll), np.sin(roll)
    about_z = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    about_x = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    about_screen = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return about_screen @ about_x @ about_z


def pose(share: float) -> np.ndarray:
    mix = min(max(share / LATE_AT, 0.0), 1.0)
    return np.array(EARLY) * (1 - mix) + np.array(LATE) * mix


def view(share: float) -> np.ndarray:
    """The 2 by 3 projection at a share of the reel."""
    return _rotation(*pose(share)[:3])[:2]


VIEW = view(1.0)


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


def page(points: np.ndarray, share: float = 1.0) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    _, _, _, scale, ox, oy = pose(share)
    return points @ view(share).T * scale + np.array([ox, oy])

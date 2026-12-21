"""Orbit, speed and Lyapunov exponents for any three-variable flow.

A flow is a function of the state and a jacobian is the matrix of its partial
derivatives. Both take and return numpy arrays.
"""

from collections.abc import Callable

import numpy as np

Flow = Callable[[np.ndarray], np.ndarray]


def rk4(flow: Flow, state: np.ndarray, dt: float) -> np.ndarray:
    k1 = flow(state)
    k2 = flow(state + dt / 2 * k1)
    k3 = flow(state + dt / 2 * k2)
    k4 = flow(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def settle(flow: Flow, start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    """Run until the orbit sits on the attractor."""
    state = np.asarray(start, float)
    for _ in range(round(duration / dt)):
        state = rk4(flow, state, dt)
    return state


def orbit(flow: Flow, start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    points = np.empty((steps, 3))
    state = np.asarray(start, float)
    for i in range(steps):
        points[i] = state
        state = rk4(flow, state, dt)
    return points


def speed(flow: Flow, points: np.ndarray) -> np.ndarray:
    return np.linalg.norm([flow(p) for p in points], axis=1)


def lyapunov(
    flow: Flow,
    jacobian: Flow,
    start: np.ndarray,
    duration: float,
    dt: float,
    every: int = 10,
    warmup: float = 20.0,
) -> np.ndarray:
    """Benettin's method: evolve three tangent vectors and re-orthonormalise
    them by Gram-Schmidt (a QR step) every `every` steps."""
    state = settle(flow, start, warmup, dt)
    frame = np.eye(3)
    total = np.zeros(3)
    steps = round(duration / dt)

    for i in range(steps):
        a1 = flow(state)
        b1 = jacobian(state) @ frame
        a2 = flow(state + dt / 2 * a1)
        b2 = jacobian(state + dt / 2 * a1) @ (frame + dt / 2 * b1)
        a3 = flow(state + dt / 2 * a2)
        b3 = jacobian(state + dt / 2 * a2) @ (frame + dt / 2 * b2)
        a4 = flow(state + dt * a3)
        b4 = jacobian(state + dt * a3) @ (frame + dt * b3)
        state = state + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        frame = frame + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        if (i + 1) % every == 0:
            frame, upper = np.linalg.qr(frame)
            frame = frame * np.sign(np.diag(upper))
            total += np.log(np.abs(np.diag(upper)))
    return total / (steps * dt)


def kaplan_yorke(exponents: np.ndarray) -> float:
    """Dimension from the first two exponents: 2 + (l1 + l2) / |l3|."""
    return 2.0 + (exponents[0] + exponents[1]) / abs(exponents[2])


def rotation(az: float, el: float, roll: float) -> np.ndarray:
    """Rotation about z by `az`, then about x by `el`, then about the screen
    axis by `roll`, all in degrees. Its first two rows are screen right and up."""
    az, el, roll = np.radians([az, el, roll])
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    cr, sr = np.cos(roll), np.sin(roll)
    about_z = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    about_x = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    about_screen = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return about_screen @ about_x @ about_z

"""The Lorenz system: the orbit, its speed, its Lyapunov exponents and the page view."""

import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0

# The reel looks at the attractor along a fixed direction: screen right is
# (RIGHT . state) and screen up is (UP . state). The bounds are the extent of a
# 2000-unit orbit in that view and the page box is where the reel puts them.
RIGHT = np.array([-0.7226, -0.0076, 0.6912])
UP = np.array([0.2196, -0.9507, 0.2190])
VIEW_X = (-0.81, 44.64)
VIEW_Y = (-16.16, 26.87)
PAGE_X = (-2.66, 3.04)
PAGE_Y = (-2.43, 3.36)


def flow(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def jacobian(state: np.ndarray) -> np.ndarray:
    x, y, z = state
    return np.array(
        [[-SIGMA, SIGMA, 0.0], [RHO - z, -1.0, -x], [y, x, -BETA]]
    )


def rk4(state: np.ndarray, dt: float) -> np.ndarray:
    k1 = flow(state)
    k2 = flow(state + dt / 2 * k1)
    k3 = flow(state + dt / 2 * k2)
    k4 = flow(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def settle(start: np.ndarray, duration: float, dt: float) -> np.ndarray:
    """Run until the orbit sits on the attractor."""
    state = np.asarray(start, float)
    for _ in range(round(duration / dt)):
        state = rk4(state, dt)
    return state


def orbit(start: np.ndarray, steps: int, dt: float) -> np.ndarray:
    points = np.empty((steps, 3))
    state = np.asarray(start, float)
    for i in range(steps):
        points[i] = state
        state = rk4(state, dt)
    return points


def speed(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm([flow(p) for p in points], axis=1)


def lyapunov(start: np.ndarray, duration: float, dt: float, every: int = 10):
    """Benettin's method: evolve three tangent vectors and re-orthonormalise
    them by Gram-Schmidt (a QR step) every `every` steps."""
    state = settle(start, 20.0, dt)
    frame = np.eye(3)
    total = np.zeros(3)
    steps = round(duration / dt)

    def tangent(s: np.ndarray, q: np.ndarray) -> np.ndarray:
        return jacobian(s) @ q

    for i in range(steps):
        a1 = flow(state)
        b1 = tangent(state, frame)
        a2 = flow(state + dt / 2 * a1)
        b2 = tangent(state + dt / 2 * a1, frame + dt / 2 * b1)
        a3 = flow(state + dt / 2 * a2)
        b3 = tangent(state + dt / 2 * a2, frame + dt / 2 * b2)
        a4 = flow(state + dt * a3)
        b4 = tangent(state + dt * a3, frame + dt * b3)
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


def page(points: np.ndarray) -> np.ndarray:
    """Map orbit points to scene units: (n, 2) of x and y."""
    right = points @ RIGHT
    up = points @ UP
    x = PAGE_X[0] + (right - VIEW_X[0]) / (VIEW_X[1] - VIEW_X[0]) * (PAGE_X[1] - PAGE_X[0])
    y = PAGE_Y[1] - (VIEW_Y[1] - up) / (VIEW_Y[1] - VIEW_Y[0]) * (PAGE_Y[1] - PAGE_Y[0])
    return np.column_stack([x, y])

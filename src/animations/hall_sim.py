"""Hall effect in a Drude metal: carriers pushed sideways until their own field stops them.

Time is in units of tau, the mean time between collisions, and speed in units of
the thermal speed v_T, so length is in v_T tau and fields in m v_T / (e tau).
The electrons drift along +x and B points along +z, which pushes them toward +y.
The charge that crosses gathers at the edges, and its field E_y grows with it.
What leaves the bar through one face comes back through the opposite one: the
inside stays neutral. Holes are the mirror image, x to -x, with the same push.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Run:
    positions: np.ndarray  # (steps, drawn, 3)
    hall_field: np.ndarray  # (steps,) E_y
    sideways: np.ndarray  # (steps,) mean v_y


def simulate(
    n: int,
    steps: int,
    dt: float,
    drift: float,
    b: float,
    b_on_at: float,
    half_bar: np.ndarray,
    gain: float = 1.2,
    drawn: int = 48,
    seed: int = 0,
) -> Run:
    """`drift` is the drift speed, `b` is omega_c tau, and `gain` is omega_p^2 tau^2."""
    rng = np.random.default_rng(seed)

    def fresh_velocity(count: int) -> np.ndarray:
        v = rng.normal(size=(count, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    pos = rng.uniform(-half_bar, half_bar, size=(n, 3))
    vel = fresh_velocity(n)
    e_y = 0.0
    positions = np.empty((steps, drawn, 3))
    hall, sideways = np.empty(steps), np.empty(steps)
    for i in range(steps):
        field = b if i * dt >= b_on_at else 0.0
        push = np.stack(
            [drift - field * vel[:, 1], field * vel[:, 0] - e_y, np.zeros(n)], axis=-1
        )
        vel = vel + push * dt
        e_y += gain * vel[:, 1].mean() * dt
        pos = (pos + vel * dt + half_bar) % (2 * half_bar) - half_bar
        hit = rng.random(n) < 1 - np.exp(-dt)
        vel[hit] = fresh_velocity(int(hit.sum()))
        positions[i] = pos[:drawn]
        hall[i], sideways[i] = e_y, vel[:, 1].mean()
    return Run(positions, hall, sideways)

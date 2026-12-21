"""Hall effect in a Drude slab: carriers in a plane with a magnetic field out of it.

Units are scene units and seconds of animation time. Carriers have charge `q`
(-1 electrons, +1 holes), feel the field `E_x = 1` and the force q v x B, and
collide at random with mean time `tau`. The slab is periodic along x and has
walls along z. A carrier that reaches a wall stays there, so charge piles up;
the pile-up field `E_z` grows with the current into the wall and pushes back,
until no net current crosses the slab. That field times the height is V_H.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Slab:
    half_width: float = 3.4
    half_height: float = 1.6


@dataclass(frozen=True)
class Run:
    positions: np.ndarray  # (frames, n, 2): x along the current, z across it
    hall_field: np.ndarray  # (frames,) E_z, in units of |b| * accel * tau
    charge: np.ndarray  # (frames,) +1 or -1


def simulate(
    n: int,
    frames: int,
    dt: float,
    tau: float,
    accel: float,
    b: float,
    thermal: float,
    slab: Slab = Slab(),
    seed: int = 0,
    b_on_at: float = 0.0,
    flip_at: float | None = None,
    gain: float = 12.0,
) -> Run:
    """`b` is the signed field along y. `flip_at` swaps electrons for holes."""
    rng = np.random.default_rng(seed)

    def fresh_velocity(count: int) -> np.ndarray:
        v = rng.normal(size=(count, 2))
        return thermal * v / np.linalg.norm(v, axis=1, keepdims=True)

    pos = np.column_stack(
        [
            rng.uniform(-slab.half_width, slab.half_width, n),
            rng.uniform(-slab.half_height, slab.half_height, n),
        ]
    )
    vel = fresh_velocity(n)
    e_z = 0.0
    positions = np.empty((frames, n, 2))
    hall = np.empty(frames)
    charge = np.empty(frames)
    scale = abs(b) * accel * tau
    for i in range(frames):
        t = i * dt
        q = 1.0 if flip_at is not None and t >= flip_at else -1.0
        field_b = b if t >= b_on_at else 0.0
        vel[:, 0] += q * (accel - field_b * vel[:, 1]) * dt
        vel[:, 1] += q * (e_z + field_b * vel[:, 0]) * dt
        if field_b:
            e_z += -gain * q * vel[:, 1].mean() * dt
        pos = pos + vel * dt
        pos[:, 0] = (pos[:, 0] + slab.half_width) % (2 * slab.half_width) - slab.half_width
        over = np.abs(pos[:, 1]) > slab.half_height
        pos[over, 1] = np.sign(pos[over, 1]) * slab.half_height
        vel[over, 1] = 0.0
        hit = rng.random(n) < 1 - np.exp(-dt / tau)
        vel[hit] = fresh_velocity(int(hit.sum()))
        positions[i] = pos
        hall[i] = e_z / scale
        charge[i] = q
    return Run(positions, hall, charge)

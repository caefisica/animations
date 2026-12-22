"""The metal and its k-space, in lattice spacings."""

from itertools import pairwise

import numpy as np

from animations.canvas import OUTLINE, Camera, Canvas, between, zoom

ELEVATION = np.radians(21.5)

ION, ION_RADIUS = np.array([160, 160, 160]), 0.21
ELECTRON, ELECTRON_RADIUS = np.array([170, 34, 22]), 0.10
TRAIL, TRAIL_RADIUS, TRAIL_FRAMES = np.array([212, 160, 153]), 0.028, 6
FIELD = np.array([28, 78, 168])
AXIS = np.array([96, 96, 98])
STATE, STATE_RADIUS = np.array([180, 180, 181]), 0.108
FILLED_RADIUS, FERMI_RADIUS = 0.215, 3
RING, RING_RADIUS = np.array([125, 36, 30]), 0.045

METAL_REACH, STATES_REACH = 2.8, 5.0  # half depth of each scene, for the fade
AXIS_TIP, AXIS_NAME = 6.58, 7.26

CORNERS = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
IONS = np.concatenate([CORNERS, CORNERS + 0.5]) - 2  # body-centred cubic
GRID = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)
STATES = GRID[np.linalg.norm(GRID, axis=1) <= 5]


def metal_camera(second: float) -> Camera:
    if second < 19:
        out = between(second, 12.65, 13.65) - between(second, 18.45, 19.05)
    else:
        out = between(second, 22.3, 23.3) - between(second, 29.45, 30.05)
    angle = np.radians(61.7 - 2.36 * second)
    return Camera(angle, *zoom(166.7, 84, out), ELEVATION)


def states_camera(second: float) -> Camera:
    out = between(second, 34.66, 35.6)
    angle = np.radians(45.5 - 2.95 * (second - 33.2))
    return Camera(angle, *zoom(69.7, 35.1, out), ELEVATION)


def ball_size(second: float) -> float:
    """The metal grows in and shrinks away at the ends of its two stretches."""
    if second < 19:
        return between(second, -0.2, 0.47) - between(second, 18.5, 18.97)
    return between(second, 19.0, 19.5) - between(second, 29.5, 29.97)


def states_grown(second: float) -> float:
    return between(second, 30, 31)


def metal(second: float, recent: np.ndarray, field: float) -> np.ndarray:
    """Ions and electrons. `recent` is (frames, electrons, 3), the last one now."""
    camera = metal_camera(second)
    canvas = Canvas(camera, METAL_REACH)
    size = ball_size(second)
    for centre in camera.view(IONS):
        canvas.ball(centre, size * ION_RADIUS, ION)
    trail = size * TRAIL_RADIUS if size > 0.25 else 0
    canvas.swarm(recent, size * ELECTRON_RADIUS, ELECTRON, trail, TRAIL)
    if field > 0.02:
        start, stop = camera.view(
            np.array([[0, 1.5, 2.77], [0, 1.5 - 3 * field, 2.77]])
        )
        head = 0.6 * field, 0.205 * field
        canvas.arrow(start, stop, 0.08 * field, head, FIELD)
    return canvas.strip()


def fill_time(states: np.ndarray) -> np.ndarray:
    """When each state is taken: the lowest energies first."""
    return 31.42 + 0.745 * np.linalg.norm(states, axis=-1)


def states(second: float) -> np.ndarray:
    """Allowed k, filled out to the Fermi sphere. Points are (n_x, n_y, n_z)."""
    camera = states_camera(second)
    canvas = Canvas(camera, STATES_REACH)
    size = states_grown(second)
    for axis in np.eye(3):
        ends = camera.view(np.outer([-6.1, AXIS_TIP * size], axis))
        canvas.arrow(*ends, 0.064, (0.46, 0.17), AXIS)
    lengths = np.linalg.norm(STATES, axis=1)
    for centre, length, start in zip(
        camera.view(STATES[:, [2, 0, 1]]), lengths, fill_time(STATES), strict=True
    ):
        filled = between(second, start, start + 0.25) if length <= FERMI_RADIUS else 0
        radius = size * STATE_RADIUS + filled * (FILLED_RADIUS - STATE_RADIUS)
        canvas.ball(centre, radius, STATE + filled * (ELECTRON - STATE))
    grown = between(second, 34.0, 34.7)
    if grown > 0:
        colour = OUTLINE + grown * (RING - OUTLINE)
        radius = grown * RING_RADIUS + (1 - grown) * canvas.outline
        angles = np.linspace(0, 2 * np.pi, 97)
        circle = FERMI_RADIUS * np.stack(
            [np.cos(angles), np.sin(angles), np.zeros(97)], axis=-1
        )
        for shift in range(3):
            ring = camera.view(np.roll(circle, shift, axis=1))
            for start, stop in pairwise(ring):
                canvas.rod(start, stop, radius, colour, outlined=False)
    return canvas.strip()


def axis_labels(second: float) -> dict[str, np.ndarray]:
    """Page position of each axis name, past the tip of its arrow."""
    camera = states_camera(second)
    return {
        name: camera.page(axis * AXIS_NAME)
        for name, axis in zip("zxy", np.eye(3), strict=True)
    }

"""The metal and its k-space: solid balls, tubes and cones without perspective.

Points are in view space, (right, up, toward the viewer) in lattice spacings,
and a depth buffer decides what hides what.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from animations import palette
from animations.marks import smooth

TOP, HEIGHT, WIDTH = 240, 1360, 1080  # the strip of the page the scenes use
FINE = 2  # samples per pixel along each axis
ELEVATION = np.radians(21.5)
LIGHT = np.array([0.17, 0.13, 0.977])  # just off the viewer's axis
PAPER = np.array([int(palette.PAPER[i : i + 2], 16) for i in (1, 3, 5)], float)

ION, ION_RADIUS = np.array([160, 160, 160]), 0.21
ELECTRON, ELECTRON_RADIUS = np.array([170, 34, 22]), 0.10
TRAIL, TRAIL_RADIUS, TRAIL_FRAMES = np.array([212, 160, 153]), 0.028, 6
# Page pixels when the metal fills the page, and thinner as the camera backs off.
OUTLINE, OUTLINE_WIDTH = np.array([40, 40, 40]), 1.2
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


@dataclass(frozen=True)
class Camera:
    angle: float  # radians
    scale: float  # pixels per spacing
    centre: float  # page y of the pivot

    def view(self, points: np.ndarray) -> np.ndarray:
        """View space of points given as (first, second, up)."""
        a, b, up = np.moveaxis(np.asarray(points, float), -1, 0)
        cos, sin = np.cos(self.angle), np.sin(self.angle)
        near = a * sin - b * cos
        return np.stack(
            [
                a * cos + b * sin,
                up * np.cos(ELEVATION) - near * np.sin(ELEVATION),
                near * np.cos(ELEVATION) + up * np.sin(ELEVATION),
            ],
            axis=-1,
        )

    def page(self, point: np.ndarray) -> np.ndarray:
        right, up, _ = self.view(point)
        return np.array([540 + self.scale * right, self.centre - self.scale * up])


class Canvas:
    def __init__(self, camera: Camera, reach: float) -> None:
        self.reach = reach
        self.outline = OUTLINE_WIDTH / np.sqrt(camera.scale * 166.7)
        self.colour = np.empty((HEIGHT * FINE, WIDTH * FINE, 3), np.float32)
        self.colour[:] = PAPER
        self.depth = np.full(self.colour.shape[:2], -np.inf, np.float32)
        scale = camera.scale * FINE
        columns, rows = np.arange(WIDTH * FINE) + 0.5, np.arange(HEIGHT * FINE) + 0.5
        self.right = (columns - 540 * FINE) / scale
        self.up = ((camera.centre - TOP) * FINE - rows) / scale

    def window(self, low: np.ndarray, high: np.ndarray) -> tuple[slice, slice] | None:
        """The samples between two corners of view space."""
        x0, x1 = np.searchsorted(self.right, (low[0], high[0]))
        y0, y1 = np.searchsorted(-self.up, (-high[1], -low[1]))
        return (slice(y0, y1), slice(x0, x1)) if x0 < x1 and y0 < y1 else None

    def put(
        self,
        at: tuple[slice, slice],
        inside: np.ndarray,
        depth: np.ndarray,
        normal: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        colour: np.ndarray,
    ) -> None:
        """Paint the samples nothing hides. Without a normal the colour is flat."""
        seen = inside & (depth > self.depth[at])
        if not seen.any():
            return
        depth = depth[seen]
        if normal is None:
            lit = np.repeat(colour[None].astype(float), len(depth), axis=0)
        else:
            facing = sum(p[seen] * way for p, way in zip(normal, LIGHT, strict=True))
            facing = np.clip(facing, 0, 1)
            lit = colour * np.minimum(0.36 + 0.95 * facing, 1)[:, None]
            lit += 0.43 * facing[:, None] ** 28 * (255 - lit)
        fade = 0.8 * np.clip((0.35 - depth / self.reach) / 1.35, 0, 1)
        lit += fade[:, None] * (PAPER - lit)
        self.depth[at][seen] = depth
        self.colour[at][seen] = lit

    def ball(self, centre: np.ndarray, radius: float, colour: np.ndarray) -> None:
        if radius <= 0:
            return
        reach = radius + self.outline
        at = self.window(centre - reach, centre + reach)
        if at is None:
            return
        x = (self.right[at[1]][None, :] - centre[0]) / radius
        y = (self.up[at[0]][:, None] - centre[1]) / radius
        rest = 1 - x**2 - y**2
        z = np.sqrt(np.maximum(rest, 0))
        normal = (np.broadcast_to(x, z.shape), np.broadcast_to(y, z.shape), z)
        self.put(at, rest > 0, centre[2] + radius * z, normal, colour)
        rim = (rest <= 0) & (x**2 + y**2 < (reach / radius) ** 2)
        self.put(at, rim, np.full(z.shape, centre[2]), None, OUTLINE)

    def rod(
        self,
        start: np.ndarray,
        stop: np.ndarray,
        radius: float,
        colour: np.ndarray,
        end_radius: float | None = None,
        outlined: bool = True,
    ) -> None:
        """A solid cylinder, or a cone when its end has another radius."""
        end_radius = radius if end_radius is None else end_radius
        self.wall(start, stop, (radius, end_radius), colour)
        if not outlined:
            return
        # The outline is a wider rod set back so that only its rim shows.
        back = np.array([0, 0, max(radius, end_radius) + self.outline])
        wider = radius + self.outline, end_radius + self.outline
        self.wall(start - back, stop - back, wider, None)

    def wall(
        self,
        start: np.ndarray,
        stop: np.ndarray,
        radii: tuple[float, float],
        colour: np.ndarray | None,
    ) -> None:
        """The surface of a rod, or its flat outline without a colour."""
        radius, end_radius = radii
        length = np.linalg.norm(stop - start)
        if length < 1e-6:
            return
        wide = max(radius, end_radius)
        at = self.window(np.minimum(start, stop) - wide, np.maximum(start, stop) + wide)
        if at is None:
            return
        ax, ay, az = (stop - start) / length
        slope = (end_radius - radius) / length
        x = self.right[at[1]][None, :] - start[0]
        y = self.up[at[0]][:, None] - start[1]
        along = x * ax + y * ay  # distance along the axis at depth zero
        wall = radius + slope * along
        # The ray meets the wall where a z^2 + 2 b z + c = 0; the larger root faces us.
        a = 1 - az**2 * (1 + slope**2)
        b = -az * (along + slope * wall)
        c = x**2 + y**2 - along**2 - wall**2
        root = b**2 - a * c
        z = (-b + np.sqrt(np.maximum(root, 0))) / a if a > 1e-9 else np.zeros_like(c)
        height = along + az * z
        inside = (root > 0) & (height >= 0) & (height <= length) & (a > 1e-9)
        spread = np.maximum(radius + slope * height, 1e-9)
        tilt = 1 / np.sqrt(1 + slope**2)
        normal = tuple(
            ((part - height * axis) / spread - slope * axis) * tilt
            for part, axis in ((x, ax), (y, ay), (z, az))
        )
        if colour is None:
            self.put(at, inside, start[2] + z, None, OUTLINE)
            return
        self.put(at, inside, start[2] + z, normal, colour)
        if abs(az) < 1e-6:
            return
        cap, cap_radius = (length, end_radius) if az > 0 else (0, radius)
        z = (cap - along) / az
        inside = x**2 + y**2 + z**2 - cap**2 < cap_radius**2
        facing = np.sign(az) * np.array([ax, ay, az])
        normal = tuple(np.full(z.shape, part) for part in facing)
        self.put(at, inside, start[2] + z, normal, colour)

    def arrow(
        self,
        start: np.ndarray,
        stop: np.ndarray,
        radius: float,
        head: tuple[float, float],
        colour: np.ndarray,
    ) -> None:
        """A shaft with a round tail and a cone of (length, radius) at its end."""
        way = (stop - start) / np.linalg.norm(stop - start)
        neck = stop - head[0] * way
        self.ball(start, radius, colour)
        self.rod(start, neck, radius, colour)
        self.rod(neck, stop, head[1], colour, end_radius=0)

    def strip(self) -> np.ndarray:
        """The scene in page pixels, (HEIGHT, WIDTH, 3) in 0..255."""
        fine = self.colour.reshape(HEIGHT, FINE, WIDTH, FINE, 3)
        return fine.mean(axis=(1, 3))


def between(second: float, start: float, stop: float) -> float:
    return smooth((second - start) / (stop - start))


def zoom(near: float, away: float, out: float) -> tuple[float, float]:
    """Scale and centre, from filling the page to leaving room for a chart."""
    return near + out * (away - near), 958 + out * (592 - 958)


def metal_camera(second: float) -> Camera:
    if second < 19:
        out = between(second, 12.65, 13.65) - between(second, 18.45, 19.05)
    else:
        out = between(second, 22.3, 23.3) - between(second, 29.45, 30.05)
    return Camera(np.radians(61.7 - 2.36 * second), *zoom(166.7, 84, out))


def states_camera(second: float) -> Camera:
    out = between(second, 34.66, 35.6)
    return Camera(np.radians(45.5 - 2.95 * (second - 33.2)), *zoom(69.7, 35.1, out))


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
    track = camera.view(recent)
    jumped = np.linalg.norm(np.diff(recent, axis=0), axis=-1) > 1
    for i in range(track.shape[1]):
        for step in np.flatnonzero(~jumped[:, i]) if size > 0.25 else ():
            ends = track[step, i], track[step + 1, i]
            canvas.rod(*ends, size * TRAIL_RADIUS, TRAIL)
        canvas.ball(track[-1, i], size * ELECTRON_RADIUS, ELECTRON)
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

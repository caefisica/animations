"""Solid balls, rods and arrows without perspective, hidden by a depth buffer.

Points are in view space, (right, up, toward the viewer) in scene units.
"""

from dataclasses import dataclass

import numpy as np

from animations import palette
from animations.marks import smooth

TOP, HEIGHT, WIDTH = 240, 1360, 1080  # the strip of the page the scenes use
FINE = 2  # samples per pixel along each axis
LIGHT = np.array([0.17, 0.13, 0.977])  # just off the viewer's axis
PAPER = np.array([int(palette.PAPER[i : i + 2], 16) for i in (1, 3, 5)], float)
# Page pixels when the scene fills the page, and thinner as the camera backs off.
OUTLINE, OUTLINE_WIDTH = np.array([40, 40, 40]), 1.2


@dataclass(frozen=True)
class Camera:
    angle: float  # radians
    scale: float  # pixels per scene unit
    centre: float  # page y of the pivot
    elevation: float  # radians

    def view(self, points: np.ndarray) -> np.ndarray:
        """View space of points given as (first, second, up)."""
        a, b, up = np.moveaxis(np.asarray(points, float), -1, 0)
        cos, sin = np.cos(self.angle), np.sin(self.angle)
        near = a * sin - b * cos
        return np.stack(
            [
                a * cos + b * sin,
                up * np.cos(self.elevation) - near * np.sin(self.elevation),
                near * np.cos(self.elevation) + up * np.sin(self.elevation),
            ],
            axis=-1,
        )

    def page(self, point: np.ndarray) -> np.ndarray:
        right, up, _ = self.view(point)
        return np.array([540 + self.scale * right, self.centre - self.scale * up])


class Canvas:
    def __init__(
        self, camera: Camera, reach: float, top: int = TOP, height: int = HEIGHT
    ) -> None:
        self.camera = camera
        self.reach = reach  # half depth of the scene, for the fade
        self.outline = OUTLINE_WIDTH / np.sqrt(camera.scale * 166.7)
        self.colour = np.empty((height * FINE, WIDTH * FINE, 3), np.float32)
        self.colour[:] = PAPER
        self.depth = np.full(self.colour.shape[:2], -np.inf, np.float32)
        scale = camera.scale * FINE
        columns, rows = np.arange(WIDTH * FINE) + 0.5, np.arange(height * FINE) + 0.5
        self.right = (columns - 540 * FINE) / scale
        self.up = ((camera.centre - top) * FINE - rows) / scale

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
        lit += self.fade(depth)[:, None] * (PAPER - lit)
        self.depth[at][seen] = depth
        self.colour[at][seen] = lit

    def fade(self, depth: np.ndarray) -> np.ndarray:
        """How much of the paper's colour shows at each depth."""
        return 0.8 * np.clip((0.35 - depth / self.reach) / 1.35, 0, 1)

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

    def swarm(
        self,
        recent: np.ndarray,
        radius: float,
        colour: np.ndarray,
        trail_radius: float,
        trail_colour: np.ndarray,
    ) -> None:
        """Balls and where they just were. `recent` is (frames, balls, 3) in the
        scene, the last frame now; a ball that crosses the edge leaves no trail."""
        track = self.camera.view(recent)
        jumped = np.linalg.norm(np.diff(recent, axis=0), axis=-1) > 0.5
        for i in range(track.shape[1]):
            for step in np.flatnonzero(~jumped[:, i]) if trail_radius > 0 else ():
                ends = track[step, i], track[step + 1, i]
                self.rod(*ends, trail_radius, trail_colour)
            self.ball(track[-1, i], radius, colour)

    def strip(self) -> np.ndarray:
        """The scene in page pixels, (height, WIDTH, 3) in 0..255."""
        fine = self.colour.reshape(-1, FINE, WIDTH, FINE, 3)
        return fine.mean(axis=(1, 3))


def between(second: float, start: float, stop: float) -> float:
    return smooth((second - start) / (stop - start))


def zoom(near: float, away: float, out: float) -> tuple[float, float]:
    """Scale and centre, from filling the page to leaving room for a chart."""
    return near + out * (away - near), 958 + out * (592 - 958)

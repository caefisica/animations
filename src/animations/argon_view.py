"""The whole box of argon as translucent balls, seen from above one corner."""

from collections.abc import Iterator

import numpy as np
from PIL import Image, ImageDraw

from animations import argon_sim as sim
from animations import palette

SIZE = 885
CENTRE = np.array([443.0, 443.6])
SCALE = 650 / sim.BOX  # pixels per sigma
AZIMUTH, ELEVATION = np.radians(49.45), np.radians(26.2)
RIGHT = np.array([np.cos(AZIMUTH), -np.sin(AZIMUTH), 0])
UP = np.array([
    -np.sin(AZIMUTH) * np.sin(ELEVATION),
    -np.cos(AZIMUTH) * np.sin(ELEVATION),
    np.cos(ELEVATION),
])  # fmt: skip
TOWARD = np.cross(RIGHT, UP)

ATOM_RADIUS, BALL_RADIUS, TRAIL_RADIUS = 19.8, 44.0, 10.5  # pixels
ATOM_OPACITY = 0.25
ATOM = np.array([120.0, 122.0, 127.0])
RED = np.array([192.0, 108.0, 94.0])
EDGE = np.array([142.0, 142.0, 144.0])
EDGE_WIDTH = 4.2
TRAIL_FRAMES = 120
TRAIL_STEPS = 5  # balls per frame of trail, close enough to read as a tube


def hex_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], float)


def project(wrapped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Panel pixels and nearness, in sigma, of positions inside the box."""
    centred = wrapped - sim.BOX / 2
    pixels = CENTRE + SCALE * np.stack([centred @ RIGHT, -(centred @ UP)], axis=-1)
    return pixels, centred @ TOWARD


def ball(canvas: np.ndarray, at: np.ndarray, radius: float) -> tuple | None:
    """The canvas window under a ball, its normals and its antialiased coverage."""
    x0, y0 = np.maximum(np.floor(at - radius - 1), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(at + radius + 2), SIZE).astype(int)
    if x0 >= x1 or y0 >= y1:
        return None
    x = (np.arange(x0, x1) - at[0])[None, :] / radius
    y = (at[1] - np.arange(y0, y1))[:, None] / radius
    r = np.sqrt(x**2 + y**2)
    z = np.sqrt(np.clip(1 - r**2, 0, 1))
    return canvas[y0:y1, x0:x1], y, z, np.clip((1 - r) * radius + 0.5, 0, 1)


def draw_atom(canvas: np.ndarray, at: np.ndarray) -> None:
    if hit := ball(canvas, at, ATOM_RADIUS):
        window, _, z, cover = hit
        shine = (z**12)[..., None]
        window += (cover * ATOM_OPACITY)[..., None] * (
            ATOM + (255 - ATOM) * shine - window
        )


def draw_red(canvas: np.ndarray, at: np.ndarray, radius: float) -> None:
    if hit := ball(canvas, at, radius):
        window, y, z, cover = hit
        facing = np.clip(0.19 * y + 0.98 * z, 0, 1)[..., None]
        colour = RED * (0.45 + 0.55 * facing) + 50 * facing**30
        window += cover[..., None] * (colour - window)


def edges(back: bool) -> np.ndarray:
    """Coverage of the three edges behind the atoms, or of the other nine."""
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    pixels, near = project(corners * sim.BOX)
    farthest = near.argmin()
    fine = 4
    image = Image.new("L", (SIZE * fine, SIZE * fine))
    pen = ImageDraw.Draw(image)
    for i in range(8):
        for j in range(i + 1, 8):
            joined = np.abs(corners[i] - corners[j]).sum() == 1
            if joined and (farthest in (i, j)) == back:
                ends = [tuple((pixels[k] + 0.5) * fine) for k in (i, j)]
                pen.line(ends, fill=255, width=round(EDGE_WIDTH * fine))
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BOX))[..., None] / 255


def trail(path: np.ndarray, frame: int, tagged: int) -> np.ndarray:
    """Where the tagged atom has been, outside its ball and put back inside the box."""
    first = max(frame - TRAIL_FRAMES, 0)
    times = np.linspace(first, frame, (frame - first) * TRAIL_STEPS + 1)
    past = path[first : frame + 1, tagged]
    points = np.stack(
        [
            np.interp(times, np.arange(first, frame + 1), past[:, axis])
            for axis in range(3)
        ],
        axis=-1,
    )
    outside = (
        np.linalg.norm(points - past[-1], axis=1) * SCALE > BALL_RADIUS - TRAIL_RADIUS
    )
    return points[outside] % sim.BOX


def panels(path: np.ndarray, tagged: int, frames: range) -> Iterator[np.ndarray]:
    """The box at each frame, (SIZE, SIZE, 3) in 0..255. `path` is unwrapped."""
    behind, front = edges(back=True), edges(back=False)
    empty = np.broadcast_to(hex_rgb(palette.PAPER), (SIZE, SIZE, 3))
    empty = empty + behind * (EDGE - empty)
    for frame in frames:
        canvas = empty.copy()
        atoms, near = project(path[frame] % sim.BOX)
        track, track_near = project(trail(path, frame, tagged))
        items = [(near[i], draw_atom, (atoms[i],)) for i in range(sim.N) if i != tagged]
        items += [
            (depth, draw_red, (at, TRAIL_RADIUS))
            for at, depth in zip(track, track_near, strict=True)
        ]
        items.append((near[tagged], draw_red, (atoms[tagged], BALL_RADIUS)))
        for _, paint, args in sorted(items, key=lambda item: item[0]):
            paint(canvas, *args)
        yield canvas + front * (EDGE - canvas)


def pick_tagged(path: np.ndarray, target: tuple[float, float]) -> int:
    """The atom of the near half that starts closest to a panel pixel."""
    pixels, near = project(path[0] % sim.BOX)
    distance = np.linalg.norm(pixels - np.array(target), axis=1)
    return int(np.where(near > 0, distance, np.inf).argmin())

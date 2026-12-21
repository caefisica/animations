"""The box of argon as shaded translucent spheres, seen along a diagonal."""

from functools import cache

import numpy as np

from animations import argon_sim as sim

SIZE = 885  # the 590 px panel of the 720 px reference, at 1080 px
SCALE = 87.0  # pixels per sigma
RADIUS = 21  # an atom, in pixels
RED = np.array([0.80, 0.31, 0.25])
NEAR_GREY, FAR_GREY = 0.58, 0.88
PAD = 140
YAW = np.pi / 4
TRAIL_FRAMES = 70


@cache
def sprite(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Shade (0..1) and a rim-weighted coverage of a sphere lit from the upper left."""
    ax = np.arange(-radius, radius + 1) / (radius + 0.5)
    x, y = np.meshgrid(ax, -ax)
    r2 = x**2 + y**2
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    light = np.clip(0.45 * -x + 0.55 * y + 0.7 * z, 0, 1)
    shade = 0.62 + 0.38 * light
    edge = np.clip((1 - np.sqrt(r2)) * (radius + 0.5), 0, 1)
    return shade, edge * (0.42 + 0.30 * (1 - z))


def project(centred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen x, screen y and nearness (0 far, 1 near) of positions about the box centre."""
    u = centred[:, 0] * np.cos(YAW) - centred[:, 1] * np.sin(YAW)
    depth = -(centred[:, 0] * np.sin(YAW) + centred[:, 1] * np.cos(YAW))
    near = (depth / sim.BOX + 0.72) / 1.44
    return SIZE / 2 + SCALE * u, SIZE / 2 - SCALE * centred[:, 2], np.clip(near, 0, 1)


def blend(canvas: np.ndarray, cx: float, cy: float, radius: int, colour, opacity: float) -> None:
    shade, cover = sprite(radius)
    x0, y0 = int(round(cx)) - radius + PAD, int(round(cy)) - radius + PAD
    side = shade.shape[0]
    if min(x0, y0) < 0 or max(x0, y0) + side > canvas.shape[0]:
        return
    window = canvas[y0 : y0 + side, x0 : x0 + side]
    a = np.clip(cover * opacity, 0, 1)[..., None]
    window[:] = window * (1 - a) + (shade[..., None] * colour) * a


def render(path: np.ndarray, frame: int, tagged: int) -> np.ndarray:
    """RGB uint8 panel for one frame. `path` holds the unwrapped positions."""
    centred = path[frame] % sim.BOX - sim.BOX / 2
    x, y, near = project(centred)
    grey = NEAR_GREY + (FAR_GREY - NEAR_GREY) * (1 - near)
    items = []  # (nearness, x, y, radius, colour, opacity)
    for i in range(sim.N):
        radius = int(RADIUS * (0.85 + 0.3 * near[i]))
        if i == tagged:
            items.append((near[i], x[i], y[i], int(radius * 1.9), RED, 2.4))
        else:
            items.append((near[i], x[i], y[i], radius, np.full(3, grey[i]), 1.0))

    past = path[max(frame - TRAIL_FRAMES, 0) : frame, tagged] - path[frame, tagged]
    if len(past):
        tx, ty, tn = project(centred[tagged] + past)
        for k in range(len(past)):
            weight = (k + 1) / (len(past) + 1)
            radius = int(RADIUS * (0.3 + 0.45 * weight))
            items.append((tn[k] - 1e-3, tx[k], ty[k], radius, RED * 0.9, 1.6))

    canvas = np.ones((SIZE + 2 * PAD, SIZE + 2 * PAD, 3))
    for _, cx, cy, radius, colour, opacity in sorted(items, key=lambda item: item[0]):
        blend(canvas, cx, cy, radius, colour, opacity)
    return (np.clip(canvas[PAD : PAD + SIZE, PAD : PAD + SIZE], 0, 1) * 255).astype(np.uint8)


def pick_tagged(path: np.ndarray, target: tuple[float, float]) -> int:
    """The atom whose first-frame screen position is nearest the wanted pixel."""
    x, y, near = project(path[0] % sim.BOX - sim.BOX / 2)
    wanted = np.array(target) * 1.5 - 65 * 1.5
    d = np.hypot(x - wanted[0], y - (target[1] - 130) * 1.5) + 400 * np.abs(near - 0.5)
    return int(d.argmin())

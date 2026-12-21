"""The shaded surface of the height field as an RGBA image on the page.

The square is turned 45 degrees so its corners sit on the screen axes and is
seen from 45 degrees up. Points are splat from far to near, then box-filtered.
"""

import numpy as np

from animations import pulsar_sim as sim

PIXELS_PER_WAVE = 76.0  # at 720 px wide, from the reference
LIFT = 2.0  # screen pixels per unit of the squashed field
PINK = np.array([0xF5, 0x1F, 0x8C]) / 255
CYAN = np.array([0x00, 0xA9, 0xC3]) / 255
PALE_PINK = np.array([0xF4, 0xBC, 0xDD]) / 255
PALE_CYAN = np.array([0xBF, 0xE6, 0xEE]) / 255
CENTRE = (360.0, 641.0)
SUPER = 2


def render(t: float, width: int = 720, height: int = 1280, grid: int = 1100) -> np.ndarray:
    scale = width / 720 * SUPER
    x, y, field = sim.height_field(grid, t)
    rho = np.hypot(x, y)
    keep = rho > sim.HOLE
    step = 2 * sim.HALF_SIDE / (grid - 1)
    gy, gx = np.gradient(field, step)
    slope = np.hypot(gx, gy)
    steep = np.clip(slope / 5.0, 0, 1)

    hue = np.where(field[..., None] >= 0, PINK, CYAN)
    pale = np.where(field[..., None] >= 0, PALE_PINK, PALE_CYAN)
    fade = (0.35 + 0.65 * np.clip(np.abs(field) * 1.5, 0, 1))[..., None]
    pale = 1 - (1 - pale) * fade
    mix = (0.05 + 0.95 * steep)[..., None]
    colour = pale * (1 - mix) + hue * mix
    colour = colour * (1 - 0.35 * steep[..., None] ** 2)

    u = PIXELS_PER_WAVE * (x + y) / np.sqrt(2)
    v = PIXELS_PER_WAVE * (y - x) / 2 + LIFT * field
    px = np.round((CENTRE[0] + u) * scale).astype(int)
    py = np.round((CENTRE[1] - v) * scale).astype(int)
    order = np.argsort(-(y - x)[keep].ravel(), kind="stable")  # far first
    px, py = px[keep].ravel()[order], py[keep].ravel()[order]
    colour = colour[keep].reshape(-1, 3)[order]

    w, h = width * SUPER, height * SUPER
    image = np.ones((h, w, 3))
    alpha = np.zeros((h, w))
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            qx, qy = np.clip(px + dx, 0, w - 1), np.clip(py + dy, 0, h - 1)
            image[qy[ok], qx[ok]] = colour[ok]
            alpha[qy[ok], qx[ok]] = 1
    image = image.reshape(height, SUPER, width, SUPER, 3).mean(axis=(1, 3))
    alpha = alpha.reshape(height, SUPER, width, SUPER).mean(axis=(1, 3))
    return np.dstack([image, alpha])

"""Translucent surfaces of atomic orbitals and densities, painted on a page.

Lengths are in units of the Bohr radius and positions in page pixels.
"""

from dataclasses import dataclass

import numpy as np

FINE = 2  # samples per pixel along each axis
COVER = 0.82  # what one lobe hides of whatever lies behind it
STEPS = 28  # places looked at along each line of sight


@dataclass(frozen=True)
class Skin:
    """A colour by how much the surface faces the viewer, and its highlight."""

    edge: tuple[float, float, float]
    facing: tuple[float, float, float]
    square: tuple[float, float, float]
    gloss: tuple[float, float, float]
    sharp: float
    light: tuple[float, float] = (0.2, 0.2)  # right and up
    far_side: float = 0  # the light seen through the ball, opposite the highlight

    def colour(self, right, up, near) -> np.ndarray:
        x, y = self.light
        ahead = np.sqrt(1 - x * x - y * y) * near
        shine = np.clip(x * right + y * up + ahead, 0, 1) ** self.sharp
        shine += self.far_side * np.clip(ahead - x * right - y * up, 0, 1) ** self.sharp
        terms = np.ones_like(near), near, near**2, shine
        parts = np.array([self.edge, self.facing, self.square, self.gloss], float)
        return np.stack(terms, axis=-1) @ parts


SHELL = Skin(
    (152, 159, 169), (-50, -23, 35), (55, 42, 13), (18, 17, 15), 50, far_side=0.7
)
CORE = Skin(
    (96, 80, 104), (-8, -112, -149), (58, 111, 133), (66, 55, 54), 6, (0.5, 0.5)
)
RED = Skin((32, 38, 47), (251, 8, -45), (-112, 18, 50), (46, 46, 45), 25)
BLUE = Skin((40, 49, 69), (-32, 38, 149), (46, 10, -48), (45, 45, 43), 25)
INNER = Skin((61, 108, 178), (-70, -90, -93), (68, 77, 80), (41, 42, 42), 6, (0.5, 0.5))
SEED = Skin((60, 28, 30), (120, 25, 20), (0, 0, 0), (40, 40, 40), 12)
DARK = Skin((25, 30, 40), (30, 30, 34), (0, 0, 0), (30, 30, 30), 12)
RED_LOBE = Skin((36, 32, 38), (240, -8, -50), (-105, 14, 42), (46, 46, 45), 25)
BLUE_LOBE = Skin((38, 46, 66), (-46, 30, 140), (40, 6, -46), (45, 45, 43), 25)


def window(centre: tuple[float, float], reach: float):
    """The part of the page a figure needs, and its samples from the centre."""
    left, right = (int(np.clip(centre[0] + s * reach, 0, 1080)) for s in (-1, 1))
    top, bottom = (int(np.clip(centre[1] + s * reach, 0, 1920)) for s in (-1, 1))
    x = (np.arange((right - left) * FINE) + 0.5) / FINE + left - centre[0]
    y = centre[1] - top - (np.arange((bottom - top) * FINE) + 0.5) / FINE
    return (slice(top, bottom), slice(left, right)), *np.meshgrid(x, y)


def lay(page: np.ndarray, where, colour: np.ndarray, cover: np.ndarray) -> None:
    """Average the samples of a figure and put it over the page."""
    rows, columns = cover.shape[0] // FINE, cover.shape[1] // FINE
    ink = (colour * cover[..., None]).reshape(rows, FINE, columns, FINE, 3)
    seen = cover.reshape(rows, FINE, columns, FINE).mean((1, 3))[..., None]
    page[where] += ink.mean((1, 3)) - seen * page[where]


def ball(
    page: np.ndarray,
    centre: tuple[float, float],
    radius: float,
    skin: Skin,
    opacity: float = 1,
) -> None:
    """A sphere. The skin of an inner one already counts what lies before it."""
    if radius < 0.3 or opacity <= 0:
        return
    where, x, y = window(centre, radius + 2)
    if not x.size:
        return
    right, up = x / radius, y / radius
    near = np.sqrt(np.clip(1 - right**2 - up**2, 0, 1))
    colour = skin.colour(right, up, near)
    lay(page, where, colour, opacity * (right**2 + up**2 < 1))


def lobes(
    page: np.ndarray,
    centre: tuple[float, float],
    scale: float,
    shape: tuple[np.ndarray, np.ndarray],
    turn: float,
    above: float,
    opacity: float = 1,
) -> None:
    """The three p orbitals of a shell: red where the wave is positive, blue where not.

    `shape` is the cosine from the axis at which the surface lies, by radius.
    The picture turns by `turn` about the vertical and is seen from `above`.
    """
    radii, cosines = shape
    tip = radii[np.flatnonzero(cosines < 1)[-1]]
    if scale * tip < 1 or opacity <= 0:
        return
    where, x, y = window(centre, scale * tip + 2)
    x, y = x / scale, y / scale
    across = np.array([np.cos(turn), 0, np.sin(turn)])
    ahead = np.array([-np.sin(turn), 0, np.cos(turn)])
    tilt = np.array(
        [
            [1, 0, 0],
            [0, np.cos(above), -np.sin(above)],
            [0, np.sin(above), np.cos(above)],
        ]
    )
    poles = [tilt @ pole for pole in (across, ahead, np.array([0, 1, 0]))]
    # Even steps in the squared radius make the lookup a plain index.
    even = np.linspace(0, tip**2, 4000)
    needed = np.interp(np.sqrt(even), radii, radii * cosines)

    def depth(pole, x, y, z):
        """How far inside the lobe around `pole` a place is."""
        square = x * x + y * y + z * z
        at = np.minimum(square * (len(even) - 1) / tip**2, len(even) - 1).astype(int)
        inside = pole[0] * x + pole[1] * y + pole[2] * z - needed[at]
        return np.where(square < tip**2, inside, -1.0)

    hits = []
    for pole, skin in [(p, RED_LOBE) for p in poles] + [(-p, BLUE_LOBE) for p in poles]:
        # A lobe lies between the nucleus and its tip and is about as wide as long.
        close = np.hypot(x - pole[0] * tip / 2, y - pole[1] * tip / 2) < 0.62 * tip
        px, py = x[close], y[close]
        span = pole[2] * tip / 2 + 0.62 * tip * np.linspace(1, -1, STEPS)
        found = np.stack([depth(pole, px, py, z) for z in span]) > 0
        any_in = found.any(0)
        for first in (True, False):
            index = found.argmax(0) if first else STEPS - 1 - found[::-1].argmax(0)
            step = -1 if first else 1
            within = span[index]
            beyond = span[np.clip(index + step, 0, STEPS - 1)]
            for _ in range(12):
                middle = (within + beyond) / 2
                there = depth(pole, px, py, middle) > 0
                within = np.where(there, middle, within)
                beyond = np.where(there, beyond, middle)
            r = np.sqrt(px**2 + py**2 + within**2) + 1e-9
            rise = np.interp(r, radii, np.gradient(radii * cosines, radii)) / r
            slope = [rise * p - n for p, n in zip((px, py, within), pole, strict=True)]
            size = np.sqrt(sum(s * s for s in slope)) + 1e-9
            face = slope[2] / size
            side = np.where(face < 0, -1, 1)
            colour = skin.colour(
                side * slope[0] / size, side * slope[1] / size, side * face
            )
            z = np.full(x.shape, -np.inf)
            z[close] = np.where(any_in, within, -np.inf)
            whole = np.zeros((*x.shape, 3))
            whole[close] = colour
            hits.append((z, whole))

    order = np.argsort(np.stack([z for z, _ in hits]), axis=0)
    picture, cover = np.zeros((*x.shape, 3)), np.zeros(x.shape)
    depths = np.take_along_axis(np.stack([z for z, _ in hits]), order, 0)
    colours = np.stack([c for _, c in hits])
    for layer in range(len(hits)):
        there = np.isfinite(depths[layer])
        colour = np.take_along_axis(colours, order[layer][None, ..., None], 0)[0]
        share = np.where(cover > 0, COVER, 1.0)[..., None]
        picture = np.where(
            there[..., None], picture + share * (colour - picture), picture
        )
        cover = np.where(there, 1.0, cover)
    lay(page, where, picture, opacity * cover)

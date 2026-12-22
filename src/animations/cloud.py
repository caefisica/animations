"""The surface of a cloud around two nuclei.

The surface has the symmetry of the axis between them, so its shape is the
squared radius at each place along that axis. Distances are in units of the
Bohr radius and positions in page pixels.
"""

from dataclasses import dataclass

import numpy as np

from animations.canvas import PAPER

# Colours of the surface by how much it faces the viewer, from 0 to 1.
FACING = [0, 0.28, 0.5, 0.75, 1]
GREY = np.array([[80, 82, 86], [103, 106, 111], [122, 126, 132], [142, 147, 154], [161, 166, 174]])  # fmt: skip
RED = np.array([1.24, 0.5, 0.42])  # of the grey, where the colour is full
BLUE = np.array([0.41, 0.68, 1.09])
SHINE = np.array([0.2, 0.22, 0.955])  # right, up and near
GLOSS = 41, 37  # strength and sharpness
FRONT = 0.73  # what the near side covers of the far one
FINE = 2
# The overlaps that begin the colour and that fill it, by the distance between nuclei.
SUM = [1.04, 2.49, 2.93, 3.87, 4.95, 5.44, 6.8], [0.87, 0.4, 0.32, 0.19, 0.1, 0.07, 0.01], [1.26, 0.96, 0.87, 0.66, 0.56, 0.51, 0.45]  # fmt: skip
DIFFERENCE = 0.54, 0.84


@dataclass(frozen=True)
class Orbital:
    """weights[0] exp(-r of the upper nucleus) + weights[1] exp(-r of the lower)."""

    apart: float
    weights: tuple[float, float] = (1, 1)

    def parts(self, along: np.ndarray, square: np.ndarray) -> tuple[np.ndarray, ...]:
        """Each term, at `along` from the middle and squared distance from the axis."""
        half = self.apart / 2
        return tuple(
            weight * np.exp(-np.sqrt((along - side * half) ** 2 + square))
            for weight, side in zip(self.weights, (1, -1), strict=True)
        )

    @property
    def norm(self) -> float:
        """The square root of the density in all space, for waves of norm 1."""
        upper, lower = self.weights
        shared = np.exp(-self.apart) * (1 + self.apart + self.apart**2 / 3)
        return float(np.sqrt(upper**2 + lower**2 + 2 * upper * lower * shared))

    @property
    def colour(self) -> np.ndarray:
        return RED if np.prod(self.weights) > 0 else BLUE

    def value(self, along: np.ndarray, square: np.ndarray) -> np.ndarray:
        return np.abs(sum(self.parts(along, square)))

    def tint(self, along: np.ndarray, square: np.ndarray) -> np.ndarray:
        """How much of the colour a place on the surface has, from 0 to 1."""
        first, second = self.parts(along, square)
        shared = 2 * np.abs(first * second) / (first**2 + second**2 + 1e-30)
        if np.prod(self.weights) < 0:
            return np.interp(shared, DIFFERENCE, (0, 1))
        ends = [np.interp(self.apart, SUM[0], tint) for tint in SUM[1:]]
        return np.interp(shared, ends, (0, 1))


@dataclass(frozen=True)
class Density:
    """upper A² + lower B² + 2 shared A B, for waves A and B of norm 1.

    A is around the upper nucleus. The surface is where its square root is at
    the level.
    """

    apart: float
    upper: float
    lower: float
    shared: float
    exponents: tuple[float, float] = (1, 1)
    ends: tuple[float, float] = (0.5, 1)  # the overlaps that begin and fill the colour
    strength: float = 1
    blue: bool = False
    tilt: float = 1  # of the upper wave over the lower, in the colour

    norm = 1.0

    def waves(self, along: np.ndarray, square: np.ndarray) -> tuple[np.ndarray, ...]:
        half = self.apart / 2
        return tuple(
            power**1.5 * np.exp(-power * np.sqrt((along - side * half) ** 2 + square))
            for power, side in zip(self.exponents, (1, -1), strict=True)
        )

    @property
    def colour(self) -> np.ndarray:
        return 1 + self.strength * ((BLUE if self.blue else RED) - 1)

    def value(self, along: np.ndarray, square: np.ndarray) -> np.ndarray:
        a, b = self.waves(along, square)
        density = self.upper * a**2 + self.lower * b**2 + 2 * self.shared * a * b
        return np.sqrt(np.maximum(density, 0))

    def tint(self, along: np.ndarray, square: np.ndarray) -> np.ndarray:
        a, b = self.waves(along, square)
        a = self.tilt * a
        return np.interp(2 * a * b / (a**2 + b**2 + 1e-30), self.ends, (0, 1))


def outline(shape: Orbital | Density, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Places along the axis and the squared radius there of the shape at `level`.

    The squared radius goes on below zero past the ends of the surface.
    """
    along = np.linspace(-shape.apart / 2 - 6, shape.apart / 2 + 6, 4001)
    low, high = np.zeros_like(along), np.full_like(along, 36.0)
    inside = shape.value(along, low) > level
    for _ in range(40):
        middle = (low + high) / 2
        within = shape.value(along, middle) > level
        low, high = np.where(within, middle, low), np.where(within, high, middle)
    beyond = np.full_like(along, -np.inf)
    for end in np.flatnonzero(inside[1:] != inside[:-1]):
        tip, inner = (end, end - 1) if inside[end] else (end + 1, end + 2)
        slope = abs((low[tip] - low[inner]) / (along[1] - along[0]))
        away = np.abs(along - along[tip])
        beyond = np.maximum(beyond, -slope * away - away**2)
    return along, np.where(inside, low, np.maximum(beyond, -99))


def paint(
    page: np.ndarray,
    orbital: Orbital | Density,
    level: float,
    centre: tuple[float, float],
    turn: float,
    scale: float,
    nucleus: float = 0.18,
    rise: float = 0.0,
) -> None:
    """Draw a cloud: red where the two waves add between the nuclei, blue where they cancel.

    The surface is where the orbital, normalised, is at `level`.

    `turn` is the lean of the axis to the right and `rise` that of its upper end
    towards the viewer, both in radians.
    """
    places, squares = outline(orbital, level * orbital.norm)
    slopes = np.gradient(squares, places)
    full = squares > 0
    half = orbital.apart / 2
    reach = half + nucleus
    if full.any():
        reach = max(reach, np.sqrt((places[full] ** 2 + squares[full]).max()))
    reach = scale * reach + 3
    left, right = (int(np.clip(centre[0] + side * reach, 0, 1080)) for side in (-1, 1))
    top, bottom = (int(np.clip(centre[1] + side * reach, 0, 1920)) for side in (-1, 1))
    if right <= left or bottom <= top:
        return
    steps = (np.arange(0, (right - left) * FINE) + 0.5) / FINE + left - centre[0]
    downs = (np.arange(0, (bottom - top) * FINE) + 0.5) / FINE + top - centre[1]
    x, y = np.meshgrid(steps / scale, -downs / scale)
    sine, cosine = np.sin(turn), np.cos(turn)
    up, across = x * sine + y * cosine, x * cosine - y * sine
    low, long = np.sin(rise), np.cos(rise)

    def shape(near: np.ndarray, up: np.ndarray, across: np.ndarray):
        """Along and off the axis, and how far inside the surface that is."""
        along, off = up * long + near * low, near * long - up * low
        return along, off, np.interp(along, places, squares) - across**2 - off**2

    deepest = up * low / long
    for _ in range(4):
        slope = np.interp(up * long + deepest * low, places, slopes)
        deepest = (up * low + slope * low / (2 * long)) / long
    depth = shape(deepest, up, across)[2]
    inside = depth > 0
    picture = np.broadcast_to(PAPER, (*x.shape, 3)).copy()
    if inside.any():
        u, c = up[inside], across[inside]
        root = np.sqrt(depth[inside])
        shares = []
        for side in (-1, 1):
            near = deepest[inside] + side * root
            for _ in range(4):
                along, off, left_over = shape(near, u, c)
                fall = np.interp(along, places, slopes) * low - 2 * off * long
                near -= left_over / (side * np.minimum(side * fall, -0.05))
            along, off, _ = shape(near, u, c)
            shares.append(orbital.tint(along, c**2 + off**2))
        share = (1 - FRONT) * shares[0] + FRONT * shares[1]
        lengthwise = -np.interp(along, places, slopes) / 2
        size = np.sqrt(lengthwise**2 + c**2 + off**2)
        rising = (lengthwise * long - off * low) / size
        facing = np.clip((lengthwise * low + off * long) / size, 0, 1)
        sideways = c / size
        shine = SHINE[0] * (rising * sine + sideways * cosine)
        shine += SHINE[1] * (rising * cosine - sideways * sine) + SHINE[2] * facing
        grey = np.stack([np.interp(facing, FACING, c) for c in GREY.T], axis=-1)
        gloss = GLOSS[0] * np.clip(shine, 0, 1) ** GLOSS[1]
        coloured = 1 + share[:, None] * (orbital.colour - 1)
        picture[inside] = grey * coloured + gloss[:, None]
    for side in (-1, 1):
        ux, uy = side * half * long * sine, side * half * long * cosine
        right_of, above = (x - ux) / nucleus, (y - uy) / nucleus
        away = np.hypot(right_of, above)
        ball = away < 1
        height = np.sqrt(1 - away[ball] ** 2)
        body = 0.74 + 0.14 * height + 0.09 * (above[ball] - right_of[ball])
        body[away[ball] > 0.86] = 0.5
        bare = np.outer(41 + 29 * height, (1, 1.02, 1.07))
        picture[ball] = np.where(
            inside[ball][:, None], body[:, None] * picture[ball], bare
        )
    colour = picture.reshape(bottom - top, FINE, right - left, FINE, 3).mean((1, 3))
    page[top:bottom, left:right] += colour - PAPER

"""The Brillouin zone of the fcc lattice and the path the bands follow."""

from itertools import combinations, permutations, product

import numpy as np

from animations.bands_sim import PATH, POINTS, path
from animations.canvas import OUTLINE, Camera, Canvas, between, zoom

CORNERS = np.array(
    sorted(
        {
            tuple(np.multiply(place, signs))
            for place in permutations((0, 0.5, 1))
            for signs in product((1, -1), repeat=3)
        }
    )
)
EDGES = [
    (start, stop)
    for start, stop in combinations(CORNERS, 2)
    if np.isclose(np.linalg.norm(start - stop), np.sqrt(0.5))
]
EDGE, EDGE_RADIUS = np.array([42, 88, 172]), 0.0125
WAY, WAY_RADIUS = np.array([172, 42, 28]), 0.022
STOP, STOP_RADIUS = np.array([66, 66, 66]), 0.043
MARKER, MARKER_RADIUS = np.array([200, 70, 55]), 0.075
# From each point to its name, right and up.
NAME_OFFSETS = {
    "L": (0.135, 0.15),
    "Γ": (-0.157, -0.123),
    "X": (0.137, 0.146),
    "W": (0.182, -0.103),
    "K": (-0.043, 0.186),
}
WAVES, WALKED, STOPS = path()


def camera(second: float) -> Camera:
    angle = np.radians(57.6 - 3 * second)
    away = between(second, 10, 10.97)
    return Camera(angle, *zoom(350, 178.5, away), np.radians(20))


def drawn(second: float) -> float:
    """How much of the path there is, in the units of STOPS."""
    return STOPS[-1] * between(second, 2.1, 5.47)


def swept(second: float) -> float | None:
    """Where on the path the bands of the chart are being computed."""
    for start, stop in ((11.33, 15), (19.7, 23.27)):
        if start < second < stop:
            return STOPS[-1] * between(second, start, stop)
    return None


def place(walked: float) -> np.ndarray:
    return np.array([np.interp(walked, WALKED, axis) for axis in WAVES.T])


def reached(second: float) -> dict[str, float]:
    """How grown the ball of each point is."""
    done = drawn(second)
    return {
        name: between(done, stop - 0.02, stop + 0.08)
        if stop
        else between(second, 2, 2.3)
        for name, stop in zip(PATH[:-1], STOPS, strict=False)
    }


def names(second: float) -> list[tuple[str, np.ndarray, float]]:
    """Each name, where it goes on the page, and its opacity."""
    view = camera(second)
    return [
        (name, view.page(POINTS[name]) + view.scale * np.array([right, -up]), grown)
        for name, grown in reached(second).items()
        for right, up in [NAME_OFFSETS[name]]
    ]


def zone(second: float) -> np.ndarray:
    view = camera(second)
    canvas = Canvas(view, 1.118)
    grown = between(second, 0.35, 1.1)
    if second > 0.15:
        colour = OUTLINE + grown * (EDGE - OUTLINE)
        radius = between(second, 0.15, 0.4) * canvas.outline
        radius += grown * (EDGE_RADIUS - radius)
        for edge in EDGES:
            canvas.rod(*view.view(np.array(edge)), radius, colour, outlined=grown > 0.5)
        for corner in view.view(CORNERS):
            canvas.ball(corner, radius, colour)
    done = drawn(second)
    for index, start in enumerate(STOPS[:-1]):
        if done > start:
            ends = np.array([place(start), place(min(done, STOPS[index + 1]))])
            canvas.rod(*view.view(ends), WAY_RADIUS, WAY)
    for name, size in reached(second).items():
        canvas.ball(view.view(np.array(POINTS[name])), size * STOP_RADIUS, STOP)
    if (walked := swept(second)) is not None:
        size = min(between(walked, 0, 0.1), between(STOPS[-1] - walked, 0, 0.1))
        canvas.ball(view.view(place(walked)), size * MARKER_RADIUS, MARKER)
    return canvas.strip()

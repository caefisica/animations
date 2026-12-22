"""The Fermi sphere among the allowed states of k-space."""

import numpy as np

from animations import fermi_gas, kspace
from animations.canvas import Camera, Canvas, between, zoom

STATES = kspace.grid(6)
LENGTHS = np.linalg.norm(STATES, axis=1)
FERMI_RADIUS = 4.1  # halfway between the last full shell, 16, and the next, 17
SURFACE = 4.24  # drawn just outside the balls of the last full shell
VECTOR = np.array([0.64, 3.27, 2.62]) / 4.24  # where k_F points
VECTOR_BLUE = np.array([62, 122, 196])
REACH, AXIS_TIP, AXIS_NAME = 6.0, 7.6, 8.2
THIN_RING, THIN_RING_RADIUS = np.array([92, 62, 60]), 0.028


def camera(second: float) -> Camera:
    out = between(second, 12.03, 13.03) - between(second, 18.43, 19.03)
    out += between(second, 21.7, 22.7)
    angle = np.radians(55.6 - 2.717 * second)
    return Camera(angle, *zoom(63.54, 31.8, out), kspace.ELEVATION)


def fill_time(lengths: np.ndarray) -> np.ndarray:
    """When each state is taken: electrons come at a steady rate, lowest first."""
    return 1.2 + 0.0617 * lengths**3


def temperature(second: float) -> float:
    """In T_F. It rises in the second scene and falls back in the third."""
    return 0.2 * (between(second, 23.3, 28.3) - between(second, 30.7, 33))


def vector_grown(second: float) -> float:
    return between(second, 9.9, 10.75) - between(second, 18.2, 18.7)


def filled(second: float) -> np.ndarray:
    """How full each state is, from 0 to 1."""
    final = fermi_gas.occupation((LENGTHS / FERMI_RADIUS) ** 2, temperature(second))
    if second > 6:
        return final
    taken = [between(second, start, start + 0.25) for start in fill_time(LENGTHS)]
    return final * taken


def sphere(second: float) -> np.ndarray:
    view = camera(second)
    canvas = Canvas(view, REACH)
    size = between(second, 0.1, 0.95)
    kspace.axes(canvas, -7.2, AXIS_TIP)
    for centre, full in zip(view.view(STATES), filled(second), strict=True):
        kspace.state(canvas, centre, size, full)
    thin = between(second, 23.3, 26.5)
    colour = kspace.RING + thin * (THIN_RING - kspace.RING)
    thick = kspace.RING_RADIUS + thin * (THIN_RING_RADIUS - kspace.RING_RADIUS)
    kspace.rings(canvas, SURFACE, between(second, 8.65, 9.3), colour, thick)
    if (grown := vector_grown(second)) > 0.02:
        ends = view.view(np.outer([0, SURFACE * grown], VECTOR))
        head = 0.6 * grown, 0.24 * grown
        canvas.arrow(*ends, 0.12 * grown, head, VECTOR_BLUE)
    return canvas.strip()

"""A camera that turns about one fixed axis at a constant rate.

Lengths on the page are pixels of a 1080x1920 frame. `share` is the position in
the reel, 0 at the first frame and 1 at the end.
"""

from dataclasses import dataclass

import numpy as np

MIRROR = np.diag([1.0, 1.0, -1.0])


def rotation(vector) -> np.ndarray:
    """The matrix of a rotation vector: axis times angle in radians."""
    vector = np.asarray(vector, float)
    angle = np.linalg.norm(vector)
    if angle == 0:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


@dataclass(frozen=True)
class Turntable:
    center: tuple[float, float, float]  # the state the camera looks at
    size: float  # state units that map to `scale` pixels
    pose: tuple[float, float, float]  # rotation vector halfway through the reel
    turn: tuple[float, float, float]  # rotation vector over the whole reel
    scale: float
    origin: tuple[float, float]  # where the center lands, in pixels from the top left
    zoom: float = 0.0  # change of log scale over the whole reel
    perspective: float = 0.005  # size over the distance to the camera

    def axes(self, share: float) -> np.ndarray:
        """Rows are screen right, screen up and toward the viewer. The frame is
        left-handed: the reels show each attractor as its mirror image in depth."""
        turned = np.asarray(self.turn) * (share - 0.5)
        return MIRROR @ rotation(self.pose) @ rotation(turned)

    def pixels_per_unit(self, share: float) -> float:
        return self.scale * np.exp(self.zoom * (share - 0.5)) / self.size

    def project(self, points: np.ndarray, share: float) -> np.ndarray:
        """Pixel positions of the states, x right and y down."""
        seen = (points - self.center) @ self.axes(share).T
        depth = 1 - self.perspective * seen[:, 2] / self.size
        xy = seen[:, :2] * self.pixels_per_unit(share) / depth[:, None]
        return self.origin + xy * [1, -1]

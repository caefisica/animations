"""The orbit as a lit 3D tube that grows frame by frame, drawn offscreen."""

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from animations import palette
from animations.attractors.camera import MIRROR, Turntable

RADIUS = 4.5  # pixels at the middle of the reel
SIDES = 12


class TubeScene:
    def __init__(self, camera: Turntable, size=(1080, 1920)):
        self.camera = camera
        self.limits = (np.inf, -np.inf)
        self.size = size
        self.radius = RADIUS / camera.pixels_per_unit(0.5)
        self.colors = LinearSegmentedColormap.from_list("speed", palette.TUBE)
        self.plotter = pv.Plotter(off_screen=True, window_size=size, lighting="light kit")
        self.plotter.set_background(palette.PAPER)
        self.plotter.enable_anti_aliasing("ssaa")

    def add(self, points: np.ndarray, speeds: np.ndarray) -> None:
        """Extend the tube. Repeat the last points of the piece before it, so no
        gap shows at the joint. The colours span the speeds drawn so far."""
        limits = (min(self.limits[0], speeds.min()), max(self.limits[1], speeds.max()))
        if limits != self.limits:
            self.limits = limits
            for actor in self.plotter.actors.values():
                actor.mapper.scalar_range = limits
        line = pv.lines_from_points(points @ MIRROR)
        line["speed"] = speeds
        self.plotter.add_mesh(
            line.tube(radius=self.radius, n_sides=SIDES),
            scalars="speed",
            cmap=self.colors,
            clim=self.limits,
            smooth_shading=True,
            ambient=0.5,
            diffuse=0.63,
            specular=0.0,
            show_scalar_bar=False,
            reset_camera=False,
            render=False,
        )

    def frame(self, share: float) -> np.ndarray:
        """The scene as (height, width, 3) bytes."""
        width, height = self.size
        view = self.camera
        # VTK cameras are right-handed, so the geometry is mirrored instead.
        axes = view.axes(share) @ MIRROR
        center = view.center @ MIRROR
        distance = view.size / view.perspective
        half = height / 2 / view.pixels_per_unit(share)
        camera = self.plotter.camera
        camera.focal_point = center
        camera.position = center + axes[2] * distance
        camera.up = axes[1]
        camera.view_angle = np.degrees(2 * np.arctan(half / distance))
        camera.clipping_range = (distance - 5 * view.size, distance + 5 * view.size)
        x, y = view.origin
        camera.SetWindowCenter(1 - 2 * x / width, 2 * y / height - 1)
        self.plotter.render()
        return np.asarray(self.plotter.screenshot(return_img=True))[..., :3]

    def close(self) -> None:
        self.plotter.close()

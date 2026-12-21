"""The height field r*h+ as a lit surface over the orbital plane."""

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from animations import palette
from animations import pulsar_sim as sim

AZIMUTH, ELEVATION = np.radians([-49.4, 45.2])  # of the viewer
ORIGIN = (541.0, 964.5)  # where the binary lands, in pixels from the top left
PIXELS_PER_WAVE = 114.0
LIFT = 0.14  # height of the tallest crest, in wavelengths
GRID = 1100
AMBIENT = 0.655  # the rest comes from the light
LIGHT = (-2.7, -4.6, 10.7)  # near enough that the far crests stay bright
EDGE = "#7F7A9E"
DOT = "#5B4FB0"
# Trough to crest. The colour saturates well before the height does.
FIELD = [
    (0.0, "#14AEBE"), (0.0625, "#31C7DC"), (0.125, "#2ECFE2"), (0.1875, "#48D4E7"),
    (0.25, "#6DDFF2"), (0.3125, "#87E6F6"), (0.375, "#99E8F9"), (0.4375, "#C7F4FF"),
    (0.5, "#FFFBFF"), (0.5625, "#FFD4F2"), (0.625, "#FFB7E3"), (0.6875, "#FBA2DC"),
    (0.75, "#F986D1"), (0.8125, "#F06AC5"), (0.875, "#EA62C0"), (1.0, "#DC5AB4"),
]  # fmt: skip


class Surface:
    def __init__(self, size=(1080, 1920)):
        width, height = size
        self.plotter = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        self.plotter.set_background(palette.PAPER)
        self.plotter.enable_anti_aliasing("ssaa")
        self.colors = LinearSegmentedColormap.from_list("field", FIELD, N=512)
        self._add_floor()

        light = pv.Light(position=LIGHT, color="white", light_type="scene light")
        light.positional = True
        light.cone_angle = 180  # shines all round, not as a spot
        self.plotter.add_light(light)
        camera = self.plotter.camera
        camera.parallel_projection = True
        camera.parallel_scale = height / 2 / PIXELS_PER_WAVE
        camera.focal_point = (0, 0, 0)
        across = 20 * np.cos(ELEVATION)
        camera.position = (
            across * np.cos(AZIMUTH),
            across * np.sin(AZIMUTH),
            20 * np.sin(ELEVATION),
        )
        camera.up = (0, 0, 1)
        camera.clipping_range = (5, 35)
        camera.SetWindowCenter(1 - 2 * ORIGIN[0] / width, 2 * ORIGIN[1] / height - 1)

    def _add_floor(self) -> None:
        """The border of the plane, a tick per wavelength and the binary."""
        h = sim.HALF_SIDE
        corners = [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0), (-h, -h, 0)]
        lines = [pv.lines_from_points(np.array(corners, float))]
        for at in range(1 - int(h), int(h)):
            lines.append(pv.Line((at, -h, 0), (at, -h + 0.1, 0)))
            lines.append(pv.Line((-h, at, 0), (-h + 0.1, at, 0)))
        for piece in lines:
            self.plotter.add_mesh(piece.tube(radius=0.012), color=EDGE, lighting=False)
        self.plotter.add_mesh(pv.Sphere(radius=0.055), color=DOT, ambient=0.5, diffuse=0.6)

    def frame(self, t: float) -> np.ndarray:
        """The surface at t periods as (height, width, 3) bytes."""
        x, y, field = sim.height_field(GRID, t)
        mesh = pv.StructuredGrid(x, y, LIFT * field)
        mesh["field"] = field.ravel(order="F")
        self.plotter.add_mesh(
            mesh,
            name="surface",
            scalars="field",
            cmap=self.colors,
            clim=(-1, 1),
            smooth_shading=True,
            ambient=AMBIENT,
            diffuse=1 - AMBIENT,
            specular=0.0,
            show_scalar_bar=False,
            reset_camera=False,
            render=False,
        )
        self.plotter.render()
        return np.asarray(self.plotter.screenshot(return_img=True))[..., :3]

    def close(self) -> None:
        self.plotter.close()

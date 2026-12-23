"""Pictures of the spike as it turns, coloured by the potential off its surface.

uv run python -m animations.spike_shots VARIANT [FIRST STOP]

Frame N of the reel shows the spike turned by N times SPIN. The pictures go to
media/spike/VARIANT, square, SIZE pixels to a side.
"""

import argparse

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from animations.spike_data import COLORS, LIMIT, SHOTS, VARIANTS, spikes

SIZE = 1080
FINE = 2  # drawn larger and shrunk
SPIN = -0.2  # degrees in a frame
TILT = 12.5  # degrees the head leans towards the eye
FAR = 1600  # Å from the eye to the middle
SCALE = 3.135  # pixels to an Å at the middle


def ramp() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("potential", COLORS)


class Stage:
    """One variant before a fixed eye and fixed lamps."""

    def __init__(self, variant: str) -> None:
        spike = spikes()[variant]
        faces = np.column_stack([np.full(len(spike.faces), 3), spike.faces])
        mesh = pv.PolyData(spike.points.astype(float), faces.ravel())
        mesh["potential"] = np.clip(spike.volts, -LIMIT, LIMIT)
        side = FINE * SIZE
        self.plot = pv.Plotter(off_screen=True, window_size=(side, side), lighting=None)
        self.actor = self.plot.add_mesh(
            mesh,
            scalars="potential",
            cmap=ramp(),
            clim=(-LIMIT, LIMIT),
            smooth_shading=True,
            show_scalar_bar=False,
            ambient=0.42,
            diffuse=0.66,
            specular=0.1,
            specular_power=18,
        )
        for place, strength in (((-0.5, -1, 0.9), 0.75), ((0.9, -1, 0.1), 0.3)):
            lamp = pv.Light(position=place, focal_point=(0, 0, 0), intensity=strength)
            lamp.positional = False
            self.plot.add_light(lamp)
        lean = np.radians(TILT)
        self.plot.camera.position = (0, -FAR * np.cos(lean), FAR * np.sin(lean))
        self.plot.camera.focal_point = (0, 0, 0)
        self.plot.camera.up = (0, 0, 1)
        self.plot.camera.view_angle = np.degrees(2 * np.arctan(SIZE / SCALE / 2 / FAR))
        self.plot.camera.clipping_range = (FAR - 300, FAR + 300)
        self.plot.enable_ssao(radius=18, bias=1.2, kernel_size=128, blur=True)

    def draw(self, frame: float) -> Image.Image:
        """The spike on nothing."""
        self.actor.orientation = (0, 0, SPIN * frame)
        self.plot.render()
        pixels = self.plot.screenshot(transparent_background=True, return_img=True)
        image = Image.fromarray(pixels).convert("RGBa")
        return image.resize((SIZE, SIZE), Image.Resampling.BOX).convert("RGBA")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("span", type=int, nargs="*", default=[0, 900])
    options = parser.parse_args()
    folder = SHOTS / options.variant
    folder.mkdir(parents=True, exist_ok=True)
    stage = Stage(options.variant)
    for frame in range(*options.span):
        stage.draw(frame).save(folder / f"{frame:04d}.png")


if __name__ == "__main__":
    main()

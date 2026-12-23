"""Pictures of molecules ray traced with PyMOL, for a part of the page."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pymol2
from PIL import Image

FAR = 200  # Å from the eye to the middle
FINE = 2  # drawn larger and shrunk, for thin outlines


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[at : at + 2], 16) for at in (1, 3, 5)]) / 255


def pdb(atoms: Iterable[tuple[str, str, str, int]], places: np.ndarray) -> str:
    """A file of atoms, each given by name, residue, chain and residue number."""
    lines = [
        f"ATOM  {index % 99999 + 1:5d}  {name:<3} {kind[:3]:>3} {chain}{number % 9999:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]}"
        for index, ((name, kind, chain, number), (x, y, z)) in enumerate(
            zip(atoms, places, strict=True)
        )
    ]
    return "\n".join([*lines, "END"])


class Stage:
    """A PyMOL whose axes are those of the page, in Å.

    `box` is the part of the page, `scale` the pixels to an Å and `spot` the
    point of the page where the origin falls.
    """

    def __init__(self, box: tuple, scale: float, spot: tuple, outline: str) -> None:
        self.box, self.scale, self.spot = box, scale, spot
        self.app = pymol2.PyMOL()
        self.app.start()
        self.cmd = cmd = self.app.cmd
        cmd.feedback("disable", "all", "everything")
        cmd.set_color("outline_", rgb(outline).tolist())
        for name, value in {
            "retain_order": 1,  # so that new places fall on the right atoms
            "orthoscopic": 1,
            "ray_trace_mode": 1,
            "ray_trace_color": "outline_",
            "ray_opaque_background": 0,
            "antialias": 1,
            "ray_shadows": 1,
            "ray_shadow_decay_factor": 0.1,
            "ambient_occlusion_mode": 1,
            "ambient_occlusion_scale": 18,
            "depth_cue": 0,
            "ambient": 0.3,
            "specular": 0.12,
            "max_threads": 4,
        }.items():
            cmd.set(name, value)

    def paint(self, name: str, colors: np.ndarray) -> None:
        """Give each atom of an object its own colour."""
        codes = [
            0x40000000 | int(red) << 16 | int(green) << 8 | int(blue)
            for red, green, blue in np.rint(255 * colors)
        ]
        space = {"codes": codes, "int": int}
        self.cmd.alter(name, "color = codes[index - 1]", space=space)
        self.cmd.recolor()

    def shoot(self, path: Path, near: float = 90, back: float = 90) -> None:
        """Save the picture; `near` and `back` cut the slab, Å from the middle."""
        left, top, right, bottom = self.box
        width, height = right - left, bottom - top
        field = np.degrees(2 * np.arctan(height / self.scale / 2 / FAR))
        self.cmd.set("field_of_view", field)
        across = (self.spot[0] - left - width / 2) / self.scale
        up = (height / 2 - (self.spot[1] - top)) / self.scale
        view = [1, 0, 0, 0, 1, 0, 0, 0, 1, across, up, -FAR, 0, 0, 0]
        self.cmd.set_view([*view, FAR - near, FAR + back, 1])
        part = path.with_suffix(".part.png")
        self.cmd.png(str(part), FINE * width, FINE * height, ray=1, quiet=1)
        with Image.open(part) as image:
            small = image.convert("RGBa").resize((width, height), Image.Resampling.BOX)
        small.convert("RGBA").save(path)
        part.unlink()

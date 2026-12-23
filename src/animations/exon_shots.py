"""Frames of nsp14, ray traced with PyMOL.

uv run --group proteins python -m animations.exon_shots catalysis [FRAMES]
FRAMES is a first and a stop frame; frames already there are kept.
"""

import argparse
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pymol2
from PIL import Image

from animations import exon_data as data
from animations.marks import smooth

SHOTS = Path("media/exon")
SIZE = 1080, 1300  # pixels, from row TOP of the page
TOP = 80
NARROW = 220, 50, 860, 810  # part of a frame that holds the small molecule
LENGTHS = {"catalysis": 750, "hinge": 840}
FAR = 200  # Å from the eye to the middle
COLORS = {
    "exon": "#D9593F",
    "mtase": "#4A73B5",
    "nsp10": "#E3A02F",
    "rna": "#A79D8E",
    "mg": "#2FBF5B",
    "zn": "#A3A3B4",
    "end": "#6B5B3C",
    "sites": "#23252E",
    "outline": "#2B2320",
}
# The molecule stands upright: nsp10 above, the methyltransferase below.
POSE = np.array(
    [(0.9006, 0.4317, 0.0501), (-0.1229, 0.1426, 0.9821), (0.4169, -0.8907, 0.1815)]
)
LARGE, SMALL, CLOSE = 8.4, 5.35, 20.3  # pixels to an Å
PLACE = {"large": (541, 835), "small": (540, 525)}  # of the middle, on the page
SITE = 538, 510  # where the two Mg end up on the page
NEARER = 21, 12, -10  # degrees the view turns, tips and rolls for the close-up
SHRINK, ZOOM = (243, 268), (488, 532)
THIN, THICK = 0.27, 0.34  # Å: thinnest tube, and radius to an Å of RMSF
LETTERS = {"N6": "A", "O6": "G", "N4": "C", "O4": "U"}


def turned(
    places: np.ndarray, across: float, tip: float = 0, roll: float = 0
) -> np.ndarray:
    """Turn about the axes of the page: the vertical, the horizontal, the eye's."""
    for degrees, (a, b) in ((across, (2, 0)), (tip, (1, 2)), (roll, (0, 1))):
        cos, sin = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        places = places.copy()
        first, second = places[:, a].copy(), places[:, b].copy()
        places[:, a], places[:, b] = (
            cos * first - sin * second,
            sin * first + cos * second,
        )
    return places


@lru_cache(maxsize=1)
def middle() -> np.ndarray:
    run = data.exon()
    chain = np.isin(run.names, ["N", "CA", "C", "O"])
    return run.shown[0][chain].mean(0)


def stand(places: np.ndarray) -> np.ndarray:
    return (places - middle()) @ POSE.T


def at(time: float) -> np.ndarray:
    """Places between two shown frames."""
    shown = data.exon().shown
    low = min(int(time), len(shown) - 2)
    return stand(shown[low] + (time - low) * (shown[low + 1] - shown[low]))


def pdb(places: np.ndarray, thick: np.ndarray) -> str:
    run = data.exon()
    lines = []
    for index, (name, part, number) in enumerate(
        zip(run.names, run.parts, run.residues, strict=True)
    ):
        chain = {"exon": "A", "mtase": "A", "nsp10": "B", "rna": "C"}.get(part, "D")
        kind = {"rna": letters().get(number), "mg": "MG", "zn": "ZN"}.get(part, "ALA")
        number += 500 * (part == "zn")
        element = part.upper() if part in ("mg", "zn") else name[0]
        x, y, z = places[index]
        label = f" {name:<3}" if len(name) < 4 and len(element) == 1 else f"{name:<4}"
        lines.append(
            f"ATOM  {index + 1:5d} {label} {kind:>3} {chain}{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{thick[index]:6.2f}          {element:>2}"
        )
    return "\n".join([*lines, "END"])


@lru_cache(maxsize=1)
def letters() -> dict[int, str]:
    run, found = data.exon(), {}
    rna = run.parts == "rna"
    for name, number in zip(run.names[rna], run.residues[rna], strict=True):
        found.setdefault(number, "U")
        if name in LETTERS and name != "O4":
            found[number] = LETTERS[name]
    return found


def thickness() -> np.ndarray:
    """Radius of the tube at each atom, from the RMSF of its residue."""
    run = data.exon()
    mean = run.rmsf.mean(0)
    size = {
        (run.parts[atom], run.residues[atom]): value
        for atom, value in zip(run.wide, mean, strict=True)
    }
    keys = zip(run.parts, run.residues, strict=True)
    return np.array([max(THICK * size.get(key, 0), THIN) for key in keys])


class Stage:
    """The molecule in PyMOL. Its axes are those of the page, in Å."""

    def __init__(self, tubes: bool = False) -> None:
        self.app = pymol2.PyMOL()
        self.app.start()
        self.cmd = cmd = self.app.cmd
        cmd.feedback("disable", "all", "everything")
        for name, color in COLORS.items():
            cmd.set_color(name, [int(color[k : k + 2], 16) / 255 for k in (1, 3, 5)])
        cmd.set("retain_order", 1)  # so that new places fall on the right atoms
        cmd.read_pdbstr(pdb(at(0), thickness()), "all_atoms")
        cmd.dss("all_atoms")
        cmd.hide("everything")
        cmd.show("cartoon", "chain A+B+C")
        cmd.color("exon", "chain A")
        cmd.color("mtase", f"chain A and resi {data.HINGE[0]}-999")
        cmd.color("nsp10", "chain B")
        cmd.color("rna", "chain C")
        cmd.show("spheres", "chain D")
        cmd.color("mg", "resn MG")
        cmd.color("zn", "resn ZN")
        cmd.set("sphere_scale", 0.85, "resn MG")
        cmd.set("sphere_scale", 0.65, "resn ZN")
        for name, value in {
            "orthoscopic": 1,
            "ray_trace_mode": 1,
            "ray_trace_color": "outline",
            "ray_opaque_background": 0,
            "antialias": 1,
            "ray_shadows": 1,
            "ray_shadow_decay_factor": 0.1,
            "ambient_occlusion_mode": 1,
            "ambient_occlusion_scale": 18,
            "depth_cue": 0,
            "ambient": 0.22,
            "specular": 0.15,
            "cartoon_loop_radius": 0.26,
            "cartoon_fancy_helices": 0,
            "cartoon_ring_mode": 3,
            "cartoon_side_chain_helper": 0,
            "ray_interior_color": "black",
            "max_threads": 4,
        }.items():
            cmd.set(name, value)
        if tubes:
            cmd.cartoon("putty", "chain A+B")
            cmd.set("cartoon_putty_transform", 7)
            cmd.set("cartoon_putty_radius", 1)
            cmd.set("cartoon_putty_scale_min", 0.1)
            cmd.set("cartoon_putty_scale_max", 9)

    def close_up(self) -> None:
        """Show the residues that hold the ions, and the nucleotide to be cut."""
        sites = "+".join(map(str, data.CATALYTIC))
        self.cmd.show(
            "sticks", f"chain A and resi {sites} and not name N+C+O and not hydro"
        )
        self.cmd.color("sites", f"chain A and resi {sites} and not name N+C+O+CA")
        self.cmd.show("sticks", "chain C and resi 7+8")
        self.cmd.color("end", "chain C and resi 7+8")
        self.cmd.set("cartoon_color", "exon", f"chain A and resi {sites}")
        self.cmd.set("stick_radius", 0.3)

    def rods(self, points: list[np.ndarray]) -> None:
        """Black balls at the centres of the domains and the hinge, joined."""
        solid = []
        for a, b in pairwise(points):
            solid += [9.0, *a, *b, 0.6, 0, 0, 0, 0, 0, 0]
        for point in points:
            solid += [6.0, 0, 0, 0, 7.0, *point, 2.3]
        self.cmd.delete("rods")
        self.cmd.load_cgo([float(value) for value in solid], "rods")

    def move(self, places: np.ndarray) -> None:
        self.cmd.load_coords(places.tolist(), "all_atoms")

    def shoot(
        self, path: Path, scale: float, at: tuple[float, float], near: float = -90
    ) -> None:
        """Save a frame with the origin at a point of the page.

        `near` is where the front of the slab cuts, in Å before the origin.
        """
        small = scale <= SMALL
        left, top, wide, low = NARROW if small else (0, 0, *SIZE)
        width, height = wide - left, low - top
        fine = 3 if small else 2  # drawn larger and shrunk, for thin outlines
        field = np.degrees(2 * np.arctan(height / scale / 2 / FAR))
        self.cmd.set("field_of_view", field)
        right = (at[0] - left - width / 2) / scale
        up = (height / 2 - (at[1] - TOP - top)) / scale
        view = [1, 0, 0, 0, 1, 0, 0, 0, 1, right, up, -FAR, 0, 0, 0]
        self.cmd.set_view([*view, FAR + near, FAR + 110, 1])
        part = path.with_suffix(".part.png")
        self.cmd.png(str(part), fine * width, fine * height, ray=1, quiet=1)
        with Image.open(part) as image:
            shrunk = image.convert("RGBa").resize((width, height), Image.Resampling.BOX)
        whole = Image.new("RGBA", SIZE)
        whole.paste(shrunk.convert("RGBA"), (left, top))
        whole.save(path)
        part.unlink()


def between(time: float, span: tuple[float, float]) -> float:
    return smooth((time - span[0]) / (span[1] - span[0]))


def catalysis(stage: Stage, frame: int, path: Path) -> None:
    turn = -60 * (1 - smooth(frame / 225))
    small, close = between(frame, SHRINK), between(frame, ZOOM)
    across, tip, roll = close * np.array(NEARER)
    places = turned(at(frame / 4), turn + across, tip, roll)
    stage.move(places)
    if close and not getattr(stage, "closed", False):
        stage.close_up()
        stage.closed = True
    scale = LARGE * (SMALL / LARGE) ** small * (CLOSE / SMALL) ** close
    place = np.array(PLACE["large"]) + small * np.subtract(
        PLACE["small"], PLACE["large"]
    )
    ions = places[data.exon().parts == "mg"].mean(0)
    offset = scale * ions[:2] * (1, -1)
    if close:
        start = np.array(PLACE["small"]) + SMALL * ions[:2] * (1, -1)
        place = start + close * (SITE - start) - offset
    near = -90 + close * (90 - ions[2] - 13)
    stage.shoot(path, scale, tuple(place), near)


def hinge(stage: Stage, frame: int, path: Path) -> None:
    if data.TUBES <= frame < data.SWING:
        span = data.SWING - data.TUBES
        sway = 7 * np.sin(2 * np.pi * (frame - data.TUBES) / span)
        stage.move(turned(at(data.played(frame)), sway))
        stage.shoot(path, SMALL, PLACE["small"])
        return
    places = at(data.played(frame))
    stage.move(places)
    if frame < data.TUBES:
        stage.shoot(path, LARGE, PLACE["large"])
        return
    run = data.exon()
    stage.rods(data.centres(data.Topology(run.names, run.parts, run.residues), places))
    stage.shoot(path, SMALL, PLACE["small"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reel", choices=LENGTHS)
    parser.add_argument("frames", type=int, nargs="*")
    args = parser.parse_args()
    folder = SHOTS / args.reel
    folder.mkdir(parents=True, exist_ok=True)
    draw = {"catalysis": catalysis, "hinge": hinge}[args.reel]
    stages = {}
    for frame in range(*(args.frames or [LENGTHS[args.reel]])):
        path = folder / f"{frame:04d}.png"
        if path.exists():
            continue
        tubes = args.reel == "hinge" and data.TUBES <= frame < data.SWING
        if tubes not in stages:
            stages[tubes] = Stage(tubes)
        draw(stages[tubes], frame, path)


if __name__ == "__main__":
    main()

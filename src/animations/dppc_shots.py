"""Cycles frames of the bilayer, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/dppc_shots.py -- --out FOLDER

Lengths are in nanometres. Three films: `warm`, the gel as it warms; `gel` and
`fluid`, the two ends of it. The eye stands still and the shots have no
background.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations.dppc_data import ROOM, SHOTS, WHOLE
from animations.dppc_sim import BEADS
from animations.helix_shots import settings, sun
from animations.ice_shots import cloud, eased, fill

SPAN = 8.0  # ns that `gel` and `fluid` show
WARMING = 190.0  # ns of heating that `warm` shows, up to where the gel gives way
AWAY, ABOVE, ASIDE = 26, 14, 26.6  # nm, and degrees over and beside the slab
WIDTH = 13.3  # nm across the picture, at the middle of the slab
CALM = {"warm": 14, "gel": 5, "fluid": 5}  # saved frames that smooth the beads
BLINK = 4  # frames a lipid takes to go out on one side and come in on the other
STRAY = 0.04  # sides of the box a lipid may go out before it comes in opposite
BLUE, ORANGE = (0.08, 0.23, 0.6), (0.76, 0.38, 0.09)
PINK, GREY = (0.7, 0.42, 0.47), (0.6, 0.62, 0.64)
KINDS = {"NC3": (BLUE, 0.27), "PO4": (ORANGE, 0.27), "GL": (PINK, 0.25)}
TAIL = GREY, 0.235


def looks() -> tuple[np.ndarray, np.ndarray]:
    """Colour and radius of the beads of a lipid."""
    kinds = [KINDS.get(bead, KINDS.get(bead[:2], TAIL)) for bead in BEADS]
    return np.array([tint for tint, _ in kinds]), np.array([size for _, size in kinds])


class Run:
    """The lipids of one film, each whole and in the box about the middle."""

    def __init__(self, file: Path, film: str) -> None:
        with np.load(file) as data:
            times, lipids, boxes = data["times"], data["lipids"], data["boxes"]
        middle, end = times[-1] / 2, times[-1]
        start, stop = {
            "warm": (middle, middle + WARMING),
            "gel": (middle - SPAN / 2, middle + SPAN / 2),
            "fluid": (end - SPAN, end),
        }[film]
        kept = (times >= start) & (times <= stop)
        lipids, boxes = lipids[kept].astype(float), boxes[kept][:, None]
        centres = lipids.mean(2)
        shapes = lipids - centres[:, :, None]
        steps = np.diff(centres, axis=0)
        turns = np.cumsum(np.round(steps / boxes[1:]), axis=0) * boxes[1:]
        centres[1:] -= turns
        centres -= centres.mean(1, keepdims=True)
        self.centres, self.shapes = (
            eased(paths, CALM[film]) for paths in (centres, shapes)
        )
        self.boxes, self.count = boxes, SHOTS[film]
        self.cells = self.settled()
        self.moved = np.any(np.diff(self.cells, axis=0), axis=2)

    def moment(self, frame: int) -> int:
        return round(frame * (len(self.centres) - 1) / (self.count - 1))

    def settled(self) -> np.ndarray:
        """The copy of the box each lipid is in at each frame, along the two sides."""
        now = [self.moment(frame) for frame in range(self.count)]
        places = (self.centres[now] / self.boxes[now])[..., :2]
        cells = np.round(places)
        for before, cell, place in zip(cells, cells[1:], places[1:], strict=False):
            near = np.abs(place - before) < 0.5 + STRAY
            cell[near] = before[near]
        return cells

    def at(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Beads of the lipids, and how much of its size each lipid has."""
        now = self.moment(frame)
        centres = self.centres[now].copy()
        centres[:, :2] -= self.cells[frame] * self.boxes[now][:, :2]
        gaps = np.abs(np.arange(self.count - 1) + 0.5 - frame)[:, None]
        nearest = np.where(self.moved, gaps, np.inf).min(0)
        return centres[:, None] + self.shapes[now], np.clip(nearest / BLINK, 0, 1)


def percent(film: str, frame: int) -> int:
    """Size of a shot, in % of 1080 px, as large as the page shows it."""
    if film != "warm":
        return 50
    return 100 if frame < WHOLE else 65


def surface() -> bpy.types.Material:
    """Satin skin that takes its colour from each sphere."""
    material = bpy.data.materials.new("skin")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    skin = nodes["Principled BSDF"].inputs
    tint = nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "tint"
    links.new(tint.outputs["Color"], skin["Base Color"])
    links.new(tint.outputs["Color"], skin["Emission Color"])
    skin["Emission Strength"].default_value = 0.12
    skin["Roughness"].default_value = 0.35
    return material


def stage() -> None:
    scene = bpy.context.scene
    sun("key", (0.35, 0.8, -1), 2.2, (1, 1, 1), 20)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (1, 1, 1, 1)
    room["Strength"].default_value = 0.55
    data = bpy.data.cameras.new("camera")
    data.clip_end = 1000
    eye = bpy.data.objects.new("camera", data)
    tilt = math.radians(ABOVE)
    eye.location = (0, -AWAY * math.cos(tilt), AWAY * math.sin(tilt))
    eye.rotation_euler = (-Vector(eye.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(eye)
    scene.camera = eye


def pose(run: Run, frame: int, atoms: bpy.types.Object) -> None:
    beads, whole = run.at(frame)
    tints, sizes = looks()
    count = len(beads)
    fill(
        atoms,
        beads.reshape(-1, 3),
        (whole[:, None] * sizes).ravel(),
        np.tile(tints, (count, 1)),
        np.zeros(beads.shape[0] * beads.shape[1]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("media/dppc/dppc.npz"))
    parser.add_argument("--out", type=Path, default=Path("media/dppc-shots"))
    parser.add_argument("--film", choices=SHOTS, nargs="*", default=list(SHOTS))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage()
    atoms = cloud(surface())
    atoms.rotation_euler = (0, 0, math.radians(ASIDE))
    for film in args.film:
        run = Run(args.data, film)
        wide = WIDTH * (1 if film == "warm" else ROOM)
        bpy.context.scene.camera.data.angle = 2 * math.atan(wide / 2 / AWAY)
        for frame in args.frames or range(SHOTS[film]):
            file = (args.out / film / f"{frame:04d}.png").resolve()
            if file.exists():
                continue
            settings(args.samples, percent(film, frame))
            pose(run, frame, atoms)
            bpy.context.scene.render.filepath = str(file)
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

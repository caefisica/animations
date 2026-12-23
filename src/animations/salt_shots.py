"""Cycles frames of the dissolving salt, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/salt_shots.py -- --out FOLDER

Lengths are in ångströms. The eye stands still, a little below the crystal,
and the shots have no background.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations.dppc_shots import surface
from animations.helix_shots import settings, sun
from animations.ice_shots import cloud, eased, fill, use_gpu
from animations.salt_sim import crystal

FRAMES = 300
AWAY, BELOW = 115, 9  # Å and degrees, where the eye stands
WIDTH = 94  # Å across the page, at the crystal
CALM_IONS, CALM_WATER = 4, 10  # saved frames over which they are averaged
SODIUM, CHLORIDE = 1.02, 1.72  # radii
OXYGEN, HYDROGEN, ARM = 0.4, 0.24, 0.62
MINT, LILAC = (0.17, 0.4, 0.33), (0.23, 0.2, 0.5)
WATER, PROTON = (0.42, 0.47, 0.6), (0.68, 0.7, 0.78)


class Run:
    """Ions and water about the crystal, without their thermal jitter."""

    def __init__(self, file: Path) -> None:
        with np.load(file) as data:
            ions, water, boxes = data["ions"], data["water"], data["boxes"]
        self.boxes = boxes[:, None]
        oxygens = water[:, :, 0]
        self.sodium = crystal()[1]
        grid = np.abs(crystal()[0]).max(1)
        middle = np.median(ions[:, grid < 0.5 * grid.max()], axis=1)[:, None]
        self.ions = eased(self.joined(ions) - middle, CALM_IONS)
        self.water = eased(self.joined(oxygens) - middle, CALM_WATER)
        self.arms = eased(water[:, :, 1:] - water[:, :, :1], CALM_WATER)

    def joined(self, places: np.ndarray) -> np.ndarray:
        """Paths without the jumps from one side of the box to the other."""
        steps = np.diff(places, axis=0) / self.boxes[1:]
        turns = np.cumsum(np.round(steps), axis=0)
        return np.concatenate([places[:1], places[1:] - turns * self.boxes[1:]])

    def at(self, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ions, oxygens and arms, wrapped into the box around the crystal."""
        now = round(frame * (len(self.ions) - 1) / (FRAMES - 1))
        box = self.boxes[now]
        ions, water = (
            10 * (places[now] - box * np.round(places[now] / box))
            for places in (self.ions, self.water)
        )
        arms = self.arms[now]
        arms = ARM * arms / np.linalg.norm(arms, axis=-1, keepdims=True)
        return ions, water, arms


def stage() -> None:
    scene = bpy.context.scene
    sun("key", (0.25, 1, -0.45), 2.0, (0.95, 0.98, 1.0), 25)
    sun("rim", (0.5, -0.75, 0.7), 9, (0.9, 0.97, 1.0), 8)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.35, 0.5, 0.85, 1)
    room["Strength"].default_value = 0.5
    data = bpy.data.cameras.new("camera")
    data.sensor_fit, data.clip_end = "HORIZONTAL", 1000
    data.angle = 2 * math.atan(WIDTH / 2 / AWAY)
    eye = bpy.data.objects.new("camera", data)
    tilt = math.radians(BELOW)
    eye.location = (0, -AWAY * math.cos(tilt), -AWAY * math.sin(tilt))
    eye.rotation_euler = (-Vector(eye.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(eye)
    scene.camera = eye


def pose(run: Run, frame: int, atoms: bpy.types.Object) -> None:
    ions, water, arms = run.at(frame)
    spots = [ions, water, water + arms[:, 0], water + arms[:, 1]]
    sizes = [
        np.where(run.sodium, SODIUM, CHLORIDE),
        *(np.full(len(water), size) for size in (OXYGEN, HYDROGEN, HYDROGEN)),
    ]
    tints = [
        np.where(run.sodium[:, None], LILAC, MINT),
        *(np.tile(tint, (len(water), 1)) for tint in (WATER, PROTON, PROTON)),
    ]
    spots, sizes, tints = map(np.concatenate, (spots, sizes, tints))
    fill(atoms, spots, sizes, tints, np.zeros(len(spots)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("media/salt/film.npz"))
    parser.add_argument("--out", type=Path, default=Path("media/salt-shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    bpy.context.scene.render.resolution_y = 1920
    if args.gpu:
        use_gpu()
    stage()
    atoms = cloud(surface())
    run = Run(args.data)
    for frame in args.frames or range(FRAMES):
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        pose(run, frame, atoms)
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

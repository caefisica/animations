"""Cycles frames of a hybrid of RNA and DNA beside a DNA duplex, run in Blender 5.3.

blender -b --factory-startup -P src/animations/helix_shots.py -- --out FOLDER

Lengths are in ångströms. The eye goes once around both helices and the lights
stay, warm on the first side and cold on the other. The background is clear.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations.helix_data import DATA, DUPLEX, HYBRID, Helix, read

FRAMES = 300
WIDE, AWAY = 60, 180  # width of the page at the middle, and distance of the eye
APART = 32  # between the two axes
TURNS = {HYBRID: 296, DUPLEX: 195}  # degrees about each axis
ATOM, HYDROXYL = 0.98, 1.7  # radii
STRANDS = np.array([(1.0, 0.42, 0.09), (0.15, 0.4, 0.95)])
BASE, GREEN = (0.72, 0.7, 0.73), (0.42, 0.8, 0.58)


def turned(helix: Helix, degrees: float, across: float) -> np.ndarray:
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    turn = np.array([(cos, -sin, 0), (sin, cos, 0), (0, 0, 1)])
    return helix.places @ turn.T + (across, 0, 0)


def skin(name: str, colour: tuple, glow: float = 0) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    inputs = material.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (*colour, 1)
    inputs["Roughness"].default_value = 0.38
    inputs["Emission Color"].default_value = (*colour, 1)
    inputs["Emission Strength"].default_value = glow
    return material


def balls(name: str, places, radius: float, material: bpy.types.Material) -> None:
    """One smooth ball for each place, all sharing a mesh."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=radius)
    first = bpy.context.object
    first.data.materials.append(material)
    first.data.shade_smooth()
    for place in places:
        ball = bpy.data.objects.new(name, first.data)
        ball.location = place
        bpy.context.collection.objects.link(ball)
    bpy.data.objects.remove(first)


def atoms() -> None:
    strands = [skin(f"strand {i}", tuple(c)) for i, c in enumerate(STRANDS)]
    base, green = skin("base", BASE), skin("hydroxyl", GREEN, 0.45)
    for name, side in ((HYBRID, -1), (DUPLEX, 1)):
        helix = read(DATA / f"{name}.pdb")
        places = turned(helix, TURNS[name], side * APART / 2)
        hydroxyl = helix.names == "O2'"
        for one, material in enumerate(strands):
            chosen = helix.spine & ~hydroxyl & (helix.strand == one)
            balls("spine", places[chosen], ATOM, material)
        balls("base", places[~helix.spine], ATOM, base)
        balls("hydroxyl", places[hydroxyl], HYDROXYL, green)


def sun(name: str, toward: tuple, power: float, colour: tuple, soft: float) -> None:
    data = bpy.data.lights.new(name, "SUN")
    data.energy, data.color, data.angle = power, colour, math.radians(soft)
    thing = bpy.data.objects.new(name, data)
    thing.rotation_euler = Vector(toward).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(thing)


def stage() -> bpy.types.Object:
    scene = bpy.context.scene
    sun("warm", (0.25, 1, -0.35), 3.2, (1.0, 0.34, 0.5), 12)
    sun("cold", (-0.2, -1, -0.45), 4.6, (0.84, 0.9, 1.0), 12)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.62, 0.55, 0.85, 1)
    room["Strength"].default_value = 0.2
    data = bpy.data.cameras.new("camera")
    data.sensor_fit, data.clip_end = "HORIZONTAL", 5000
    data.angle = 2 * math.atan(WIDE / 2 / AWAY)
    eye = bpy.data.objects.new("camera", data)
    scene.collection.objects.link(eye)
    scene.camera = eye
    return eye


def around(frame: int) -> float:
    """Angle of the eye: once around, slow where the reel starts again."""
    time = frame / FRAMES
    return 2 * math.pi * time * time * (3 - 2 * time)


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = 1080
    render.resolution_percentage = percent
    render.film_transparent = True
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.use_persistent_data = True
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = "Standard"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/helix-shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--percent", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    eye = stage()
    atoms()
    for frame in args.frames or range(FRAMES):
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        angle = around(frame)
        eye.location = (AWAY * math.sin(angle), -AWAY * math.cos(angle), 0)
        eye.rotation_euler = (math.pi / 2, 0, angle)
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

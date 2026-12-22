"""Cycles frames of the silicon crystal, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/silicon_shots.py -- --data media/silicon.npz
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Frames where the crystal starts from the width of the page.
PAGE = (*range(130), *range(688, 714))
BOX = (*range(288, 492), *range(714, 900))
PAGE_SIDE, BOX_SIDE = 1080, 690  # pixels
WIDTH = 1.916  # cube sides across the picture
RISE = math.radians(33.3)
STAND = math.radians(80)  # the crystal's own turn, which puts a bonded corner in front
ORBIT = math.radians(0.1)  # the camera's turn about the crystal, per frame
FLOOR = -0.868  # below the centre of the cube, in cube sides
LAMP = Vector((-2.65, -2.4, 3.6))

ATOM, ROD, EDGE = 0.065, 0.0135, 0.0028  # radii, in cube sides
GREY, STEEL, RED = (0.31, 0.325, 0.355), (0.40, 0.415, 0.44), (0.51, 0.12, 0.078)


def paint(
    name: str, colour: tuple[float, float, float], rough: float
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    surface = material.node_tree.nodes["Principled BSDF"]
    surface.inputs["Base Color"].default_value = (*colour, 1)
    surface.inputs["Roughness"].default_value = rough
    return material


def place(owner: bpy.types.Object, material: bpy.types.Material) -> None:
    thing = bpy.context.object
    thing.data.materials.append(material)
    thing.parent = owner
    bpy.ops.object.shade_smooth()


def ball(owner: bpy.types.Object, at: Vector, material: bpy.types.Material) -> None:
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=64, ring_count=32, radius=ATOM, location=at
    )
    place(owner, material)


def rod(
    owner: bpy.types.Object,
    ends: np.ndarray,
    radius: float,
    material: bpy.types.Material,
) -> None:
    start, stop = map(Vector, ends)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=radius,
        depth=(stop - start).length,
        location=(start + stop) / 2,
    )
    bpy.context.object.rotation_euler = (
        (stop - start).to_track_quat("Z", "Y").to_euler()
    )
    place(owner, material)


def crystal(data: dict[str, np.ndarray]) -> None:
    """The cube of silicon about the origin, one object."""
    bpy.ops.object.empty_add()
    owner = bpy.context.object
    owner.rotation_euler[2] = STAND
    grey, steel = paint("atom", GREY, 0.35), paint("rod", STEEL, 0.4)
    wire, red = paint("wire", (0.42, 0.42, 0.42), 0.6), paint("charge", RED, 0.38)
    for at in data["atoms"]:
        ball(owner, Vector(at - 0.5), grey)
    for ends in data["bonds"]:
        rod(owner, ends - 0.5, ROD, steel)
    for ends in data["edges"]:
        rod(owner, ends - 0.5, EDGE, wire)
        bpy.context.object.visible_shadow = False
    mesh = bpy.data.meshes.new("charge")
    mesh.from_pydata((data["points"] - 0.5).tolist(), [], data["faces"].tolist())
    mesh.shade_smooth()
    mesh.materials.append(red)
    charge = bpy.data.objects.new("charge", mesh)
    charge.parent = owner
    bpy.context.collection.objects.link(charge)


def stage() -> None:
    """A white floor, a lamp up on one side and a pale room."""
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, FLOOR))
    bpy.context.object.data.materials.append(paint("floor", (0.86, 0.873, 0.885), 0.5))

    data = bpy.data.lights.new("lamp", "AREA")
    data.shape, data.size, data.energy = "DISK", 0.9, 235
    lamp = bpy.data.objects.new("lamp", data)
    lamp.location = LAMP
    lamp.rotation_euler = (-LAMP).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)

    world = bpy.data.worlds.new("room")
    bpy.context.scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (1.0, 1.0, 1.0, 1)
    room["Strength"].default_value = 0.56


def camera() -> bpy.types.Object:
    data = bpy.data.cameras.new("camera")
    data.type, data.ortho_scale = "ORTHO", WIDTH
    eye = bpy.data.objects.new("camera", data)
    bpy.context.collection.objects.link(eye)
    bpy.context.scene.camera = eye
    return eye


def aim(eye: bpy.types.Object, frame: int) -> None:
    turn = ORBIT * frame
    out = Vector((math.sin(turn), -math.cos(turn), math.tan(RISE))).normalized()
    eye.location = 20 * out
    eye.rotation_euler = (math.pi / 2 - RISE, 0, turn)


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_percentage = percent
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    render.use_persistent_data = True
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = "Standard"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("media/silicon-shots"))
    parser.add_argument("--frames", type=int, nargs="*", default=(*PAGE, *BOX))
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--percent", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    stage()
    with np.load(args.data) as data:
        crystal(dict(data))
    eye = camera()
    for frame in args.frames:
        path = (args.out / f"{frame:04d}.png").resolve()
        if path.exists():
            continue
        aim(eye, frame)
        render = bpy.context.scene.render
        render.resolution_x = render.resolution_y = (
            PAGE_SIDE if frame in PAGE else BOX_SIDE
        )
        render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

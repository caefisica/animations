"""Cycles frames of the breaking vortex, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/cascade_shots.py
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Whole page until the picture has shrunk into its box.
PAGE, BOX = range(144), range(144, 480)
PAGE_SIDE, BOX_SIDE = 1080, 690  # pixels
WIDTH = 1.844  # box sides across the picture
RISE = math.radians(32.8)
START, ORBIT = math.radians(10.05), math.radians(40 / 300)  # and turn per frame
FLOOR = -0.505  # below the centre of the box, in box sides
LAMP = Vector((-2.65, -2.4, 3.6))
GLOW = 0.16  # keeps the insides of the tubes blue
EDGE = 0.0021  # radius, in box sides
BLUES = (  # height in the box, colour
    (0.0, (0.004, 0.047, 0.18)),
    (0.45, (0.035, 0.145, 0.36)),
    (0.6, (0.08, 0.21, 0.40)),
    (1.0, (0.30, 0.45, 0.60)),
)


def paint(
    name: str, colour: tuple[float, float, float], rough: float
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    surface = material.node_tree.nodes["Principled BSDF"]
    surface.inputs["Base Color"].default_value = (*colour, 1)
    surface.inputs["Roughness"].default_value = rough
    return material


def blue() -> bpy.types.Material:
    """Dark at the floor of the box and pale at its top."""
    material = paint("blue", BLUES[-1][1], 0.3)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    place = nodes.new("ShaderNodeNewGeometry")
    split = nodes.new("ShaderNodeSeparateXYZ")
    height = nodes.new("ShaderNodeMapRange")
    height.inputs["From Min"].default_value = -0.5
    height.inputs["From Max"].default_value = 0.5
    ramp = nodes.new("ShaderNodeValToRGB")
    stops = ramp.color_ramp.elements
    while len(stops) < len(BLUES):
        stops.new(0.5)
    for stop, (at, colour) in zip(stops, BLUES, strict=True):
        stop.position, stop.color = at, (*colour, 1)
    links.new(place.outputs["Position"], split.inputs["Vector"])
    links.new(split.outputs["Z"], height.inputs["Value"])
    links.new(height.outputs["Result"], ramp.inputs["Fac"])
    surface = nodes["Principled BSDF"].inputs
    surface["Emission Strength"].default_value = GLOW
    links.new(ramp.outputs["Color"], surface["Base Color"])
    links.new(ramp.outputs["Color"], surface["Emission Color"])
    return material


def wires() -> None:
    wire = paint("wire", (0.13, 0.13, 0.13), 0.6)
    for axis in range(3):
        for corner in range(4):
            at = [0.5 - (corner & 1), 0.5 - (corner >> 1)]
            at.insert(axis, 0)
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=16, radius=EDGE, depth=1, location=at,
                rotation=((0, math.pi / 2, 0), (math.pi / 2, 0, 0), (0, 0, 0))[axis],
            )  # fmt: skip
            bpy.context.object.data.materials.append(wire)
            bpy.context.object.visible_shadow = False


def stage() -> None:
    """A white floor, a lamp up on one side and a pale room."""
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, FLOOR))
    bpy.context.object.data.materials.append(paint("floor", (0.86, 0.873, 0.885), 0.5))

    data = bpy.data.lights.new("lamp", "AREA")
    data.shape, data.size, data.energy = "DISK", 0.9, 205
    lamp = bpy.data.objects.new("lamp", data)
    lamp.location = LAMP
    lamp.rotation_euler = (-LAMP).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)

    world = bpy.data.worlds.new("room")
    bpy.context.scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (1.0, 1.0, 1.0, 1)
    room["Strength"].default_value = 0.6


def camera() -> bpy.types.Object:
    data = bpy.data.cameras.new("camera")
    data.type, data.ortho_scale = "ORTHO", WIDTH
    eye = bpy.data.objects.new("camera", data)
    bpy.context.collection.objects.link(eye)
    bpy.context.scene.camera = eye
    return eye


def aim(eye: bpy.types.Object, frame: int) -> None:
    turn = START + ORBIT * frame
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
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 8
    scene.view_settings.view_transform = "Standard"


def use_gpu() -> None:
    """Render on an NVIDIA card with OptiX."""
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = "OPTIX"
    cycles.refresh_devices()
    for device in cycles.devices:
        device.use = device.type == "OPTIX"
    bpy.context.scene.cycles.device = "GPU"
    bpy.context.scene.cycles.denoising_use_gpu = True


def load(thing: bpy.types.Object, source: Path, material: bpy.types.Material) -> None:
    """Give the object the surface kept in the file."""
    old = thing.data
    with np.load(source) as data:
        points, faces = data["points"], data["faces"]
    mesh = bpy.data.meshes.new("vortex")
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    mesh.materials.append(material)
    thing.data = mesh
    bpy.data.meshes.remove(old)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("media/cascade"))
    parser.add_argument("--out", type=Path, default=Path("media/cascade-shots"))
    parser.add_argument("--frames", type=int, nargs="*", default=(*PAGE, *BOX))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    if args.gpu:
        use_gpu()
    stage()
    wires()
    vortex = bpy.data.objects.new("vortex", bpy.data.meshes.new("none"))
    bpy.context.collection.objects.link(vortex)
    material, eye = blue(), camera()
    last = int(max(args.data.glob("spin-*.npz")).stem[-4:])
    for frame in args.frames:
        path = (args.out / f"{frame:04d}.png").resolve()
        if path.exists():
            continue
        load(vortex, args.data / f"spin-{min(frame, last):04d}.npz", material)
        aim(eye, frame)
        render = bpy.context.scene.render
        render.resolution_x = render.resolution_y = (
            PAGE_SIDE if frame in PAGE else BOX_SIDE
        )
        render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

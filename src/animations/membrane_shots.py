"""Cycles frames of a neuron's membrane, cut open, run in Blender 5.3.

blender -b --factory-startup -P src/animations/membrane_shots.py -- --out FOLDER

Lengths are in ångströms. The background is clear.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations.membrane_data import FRAMES, FRONT, Membrane

WIDE, AWAY = 122, 210  # width of the page at the cut, and distance of the eye
DOWN = 11  # degrees that the eye looks down
AIM = 6  # height at the cut in the middle of the page
SWING = 7  # degrees to each side
BLUR = 1.1  # radius of the opening of the lens


def surface() -> bpy.types.Material:
    material = bpy.data.materials.new("atoms")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    tint = nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "tint"
    skin = nodes["Principled BSDF"].inputs
    links.new(tint.outputs["Color"], skin["Base Color"])
    skin["Roughness"].default_value = 0.45
    return material


def cloud(material: bpy.types.Material) -> bpy.types.Object:
    """A mesh whose vertices Cycles draws as perfect spheres."""
    thing = bpy.data.objects.new("atoms", bpy.data.meshes.new("atoms"))
    bpy.context.collection.objects.link(thing)
    tree = bpy.data.node_groups.new("spheres", "GeometryNodeTree")
    for way in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            "Geometry", in_out=way, socket_type="NodeSocketGeometry"
        )
    start, end = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
    points = tree.nodes.new("GeometryNodeMeshToPoints")
    radius = tree.nodes.new("GeometryNodeInputNamedAttribute")
    radius.data_type = "FLOAT"
    radius.inputs["Name"].default_value = "size"
    paint = tree.nodes.new("GeometryNodeSetMaterial")
    paint.inputs["Material"].default_value = material

    links = tree.links
    links.new(start.outputs[0], points.inputs["Mesh"])
    links.new(radius.outputs["Attribute"], points.inputs["Radius"])
    links.new(points.outputs[0], paint.inputs["Geometry"])
    links.new(paint.outputs[0], end.inputs[0])
    thing.modifiers.new("spheres", "NODES").node_group = tree
    return thing


def fill(thing: bpy.types.Object, spots, sizes, tints) -> None:
    mesh = thing.data
    mesh.clear_geometry()
    mesh.vertices.add(len(spots))
    mesh.vertices.foreach_set("co", spots.astype(np.float32).ravel())
    tints = np.c_[tints, np.ones(len(tints))]
    for name, kind, field, values in (
        ("size", "FLOAT", "value", sizes),
        ("tint", "FLOAT_COLOR", "color", tints),
    ):
        made = mesh.attributes.new(name, kind, "POINT")
        made.data.foreach_set(field, values.astype(np.float32).ravel())
    mesh.update()


def sun(name: str, toward: tuple, power: float, colour: tuple, soft: float) -> None:
    data = bpy.data.lights.new(name, "SUN")
    data.energy, data.color, data.angle = power, colour, math.radians(soft)
    thing = bpy.data.objects.new(name, data)
    thing.rotation_euler = Vector(toward).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(thing)


def stage() -> bpy.types.Object:
    scene = bpy.context.scene
    sun("key", (0.45, 0.8, -0.75), 1.9, (1.0, 0.97, 0.95), 25)
    sun("back", (-0.3, -1, -0.5), 1.6, (0.85, 0.93, 1.0), 15)

    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.75, 0.82, 0.88, 1)
    room["Strength"].default_value = 0.55

    data = bpy.data.cameras.new("camera")
    data.sensor_fit, data.clip_end = "HORIZONTAL", 5000
    data.angle = 2 * math.atan(WIDE / 2 / AWAY)
    data.dof.use_dof = True
    data.dof.focus_distance = AWAY + 12
    # Blender takes the sensor in mm and the scene in m.
    data.dof.aperture_fstop = data.lens / 1000 / (2 * BLUR)
    eye = bpy.data.objects.new("camera", data)
    scene.collection.objects.link(eye)
    scene.camera = eye
    return eye


def look(eye: bpy.types.Object, frame: int) -> None:
    """Swing slowly about the middle of the cut."""
    turn = math.radians(-SWING * math.cos(math.pi * frame / (FRAMES - 1)))
    down = math.radians(DOWN)
    aim = Vector((0, -FRONT, AIM))
    level = AWAY * math.cos(down)
    eye.location = aim + Vector(
        (level * math.sin(turn), -level * math.cos(turn), AWAY * math.sin(down))
    )
    eye.rotation_euler = (math.pi / 2 - down, 0, turn)


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = 1080, 1920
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


def use_gpu() -> None:
    """Render on an NVIDIA card with OptiX."""
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = "OPTIX"
    cycles.refresh_devices()
    for device in cycles.devices:
        device.use = device.type == "OPTIX"
    bpy.context.scene.cycles.device = "GPU"
    bpy.context.scene.cycles.denoising_use_gpu = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/membrane-shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    if args.gpu:
        use_gpu()
    eye, atoms, run = stage(), cloud(surface()), Membrane()
    for frame in args.frames or range(FRAMES):
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        look(eye, frame)
        fill(atoms, *run.balls(frame))
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

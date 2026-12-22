"""Cycles frames of the ball adrift in liquid argon, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/tracer_shots.py
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SIDES = np.array([21.0, 34.0])  # the layer repeats across the page
WIDTH = 15.4  # argon diameters across the picture, at the ball
FAR = 60.0
ATOM, BALL, TRAIL = 0.405, 0.86, 0.085  # radii
CALM = 12  # frames over which the camera follows the ball
PALE = (0.39, 0.42, 0.445)
SHADE = (0.008, 0.018, 0.037)  # what the darkest gaps keep
COPPER = (0.62, 0.15, 0.065)
PATH = (0.85, 0.36, 0.2)
BACKDROP = (0.32, 0.38, 0.45)


def followed(ball: np.ndarray) -> np.ndarray:
    """The ball's way across the page without its jitter."""
    reach = 3 * CALM
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / CALM) ** 2)
    padded = np.pad(ball, ((reach, reach), (0, 0)), mode="edge")
    smooth = [np.convolve(axis, weights / weights.sum(), "valid") for axis in padded.T]
    return np.stack(smooth, 1)


def matte(name: str, colour: tuple[float, float, float], rough: float):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    surface = material.node_tree.nodes["Principled BSDF"].inputs
    surface["Base Color"].default_value = (*colour, 1)
    surface["Roughness"].default_value = rough
    return material


def glowing(name: str, colour: tuple[float, float, float], strength: float = 1):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    glow = nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*colour, 1)
    glow.inputs["Strength"].default_value = strength
    links.new(glow.outputs[0], nodes["Material Output"].inputs["Surface"])
    return material


def ball(name: str, radius: float, material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=radius)
    thing = bpy.context.object
    thing.name = name
    thing.data.shade_smooth()
    thing.data.materials.append(material)
    return thing


def sun(name: str, toward: tuple, power: float, colour: tuple, soft: float) -> None:
    data = bpy.data.lights.new(name, "SUN")
    data.energy, data.color, data.angle = power, colour, math.radians(soft)
    thing = bpy.data.objects.new(name, data)
    thing.rotation_euler = Vector(toward).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(thing)


def stage() -> None:
    """The page is the xy plane and the eye looks down z."""
    scene = bpy.context.scene
    sun("key", (0.5, -0.65, -1), 2.3, (1.0, 0.98, 0.95), 25)
    data = bpy.data.lights.new("rim", "POINT")
    data.energy, data.color, data.shadow_soft_size = 60000, (0.6, 0.82, 1.0), 0.8
    rim = bpy.data.objects.new("rim", data)
    rim.location = (10, 12, -13)
    scene.collection.objects.link(rim)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.2, 0.39, 0.74, 1)
    room["Strength"].default_value = 0.5
    bpy.ops.mesh.primitive_plane_add(size=90, location=(0, 0, -9))
    backdrop = bpy.context.object
    backdrop.data.materials.append(glowing("backdrop", BACKDROP))
    backdrop.visible_shadow = backdrop.visible_diffuse = False
    data = bpy.data.cameras.new("camera")
    data.sensor_fit = "HORIZONTAL"
    data.angle = 2 * math.atan(WIDTH / 2 / FAR)
    eye = bpy.data.objects.new("camera", data)
    eye.location = (0, 0, FAR)
    scene.collection.objects.link(eye)
    scene.camera = eye


def crowd() -> bpy.types.Object:
    """A mesh with an argon atom at every vertex."""
    holder = bpy.data.objects.new("argon", bpy.data.meshes.new("argon"))
    bpy.context.collection.objects.link(holder)
    argon = matte("argon", PALE, 0.5)
    surface = argon.node_tree.nodes["Principled BSDF"].inputs
    surface["Emission Color"].default_value = (*SHADE, 1)
    surface["Emission Strength"].default_value = 1
    atom = ball("atom", ATOM, argon)
    atom.parent = holder
    holder.instance_type = "VERTS"
    return holder


def place(holder: bpy.types.Object, spots: np.ndarray) -> None:
    mesh = holder.data
    mesh.clear_geometry()
    mesh.vertices.add(len(spots))
    mesh.vertices.foreach_set("co", spots.astype(np.float32).ravel())
    mesh.update()


def trail() -> bpy.types.Object:
    curve = bpy.data.curves.new("path", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth, curve.bevel_resolution = TRAIL, 3
    curve.use_fill_caps = True
    curve.materials.append(glowing("path", PATH, 0.9))
    thing = bpy.data.objects.new("path", curve)
    bpy.context.collection.objects.link(thing)
    return thing


def draw(thing: bpy.types.Object, points: np.ndarray) -> None:
    thing.data.splines.clear()
    if len(points) < 2:
        return
    line = thing.data.splines.new("POLY")
    line.points.add(len(points) - 1)
    line.points.foreach_set("co", np.c_[points, np.ones(len(points))].ravel())


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = 1080, 1920
    render.resolution_percentage = percent
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    render.use_persistent_data = True
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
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
    parser.add_argument("--data", type=Path, default=Path("media/tracer.npy"))
    parser.add_argument("--out", type=Path, default=Path("media/tracer-shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    if args.gpu:
        use_gpu()
    stage()
    holder, path = crowd(), trail()
    copper = ball("ball", BALL, matte("copper", COPPER, 0.45))
    bodies = np.load(args.data).astype(float)
    centre = followed(bodies[:, 0, :2])
    for frame in args.frames or range(len(bodies)):
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        shift = np.append(centre[frame], 0)
        atoms = bodies[frame, 1:] - shift
        atoms[:, :2] -= SIDES * np.round(atoms[:, :2] / SIDES)
        place(holder, atoms)
        draw(path, bodies[: frame + 1, 0] - shift)
        copper.location = bodies[frame, 0] - shift
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

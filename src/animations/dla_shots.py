"""Cycles frames of the copper aggregate, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/dla_shots.py -- --runs media/dla.npz
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

CUT, STOP = 122, 272  # first frame of the view from above, and the end of the shots
GROWN = 264  # frame at which the last particle arrives
SCALE = 0.01  # scene units per lattice site
BEAD = 0.72  # radius of a particle, in sites
SIDE = 1080

LENS = 88.3
SEED = Vector((0, 0, 0))
OBLIQUE = Vector((-0.73, -3.6, 2.15))
PITCH, YAW = math.radians(26.6), math.radians(13.9)
SWAY = math.radians(5)  # how far the camera turns about the seed in its shot
ABOVE = 13.0

DARK, MIDDLE, PALE = (0.13, 0.055, 0.038), (0.60, 0.215, 0.085), (0.95, 0.47, 0.25)


def arrived(frame: int, count: int) -> int:
    """Particles on the floor: the radius grows evenly, so N follows r^1.7."""
    if frame < CUT:
        return count
    share = min((frame - CUT + 1) / (GROWN - CUT), 1)
    return max(round(count * share**1.7), 1)


def shader(name: str) -> tuple[bpy.types.Material, bpy.types.Node]:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    return material, material.node_tree.nodes["Principled BSDF"]


def copper() -> bpy.types.Material:
    material, surface = shader("copper")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    tone = nodes.new("ShaderNodeAttribute")
    tone.attribute_name = "tone"
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*DARK, 1)
    ramp.color_ramp.elements[1].color = (*PALE, 1)
    middle = ramp.color_ramp.elements.new(0.45)
    middle.color = (*MIDDLE, 1)
    links.new(tone.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], surface.inputs["Base Color"])
    surface.inputs["Metallic"].default_value = 0.6
    surface.inputs["Roughness"].default_value = 0.3
    return material


def beads(sites: np.ndarray, count: int, material: bpy.types.Material) -> None:
    """The first `count` of the sites as a point cloud, which Cycles draws as spheres."""
    if old := bpy.data.objects.get("beads"):
        cloud = old.data
        bpy.data.objects.remove(old)
        bpy.data.pointclouds.remove(cloud)
    cloud = bpy.data.pointclouds.new("beads")
    cloud.resize(count)
    at = np.column_stack([sites[:count], np.full(count, BEAD)]) * SCALE
    values = {
        "position": ("FLOAT_VECTOR", "vector", at.ravel()),
        "radius": ("FLOAT", "value", np.full(count, BEAD * SCALE)),
        "tone": ("FLOAT", "value", np.arange(count) / len(sites)),
    }
    for name, (kind, field, value) in values.items():
        attribute = cloud.attributes.get(name) or cloud.attributes.new(
            name, kind, "POINT"
        )
        attribute.data.foreach_set(field, value.astype(np.float32))
    cloud.materials.append(material)
    bpy.context.collection.objects.link(bpy.data.objects.new("beads", cloud))


def stage() -> None:
    """A satin floor, a window behind the aggregate and a pale room."""
    bpy.ops.mesh.primitive_plane_add(size=400)
    material, surface = shader("floor")
    surface.inputs["Base Color"].default_value = (0.36, 0.42, 0.47, 1)
    surface.inputs["Roughness"].default_value = 0.07
    bpy.context.object.data.materials.append(material)

    window = bpy.data.lights.new("window", "AREA")
    window.shape = "RECTANGLE"
    window.size, window.size_y = 8.6, 4.6
    window.energy = 2600
    window.color = (1, 0.98, 0.95)
    lamp = bpy.data.objects.new("window", window)
    turn, rise = math.radians(-2.5), math.radians(29)
    lamp.location = 15 * Vector(
        (
            math.sin(turn) * math.cos(rise),
            math.cos(turn) * math.cos(rise),
            math.sin(rise),
        )
    )
    lamp.rotation_euler = (SEED - lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)

    key = bpy.data.lights.new("key", "AREA")
    key.size, key.energy = 2.5, 800
    lamp = bpy.data.objects.new("key", key)
    lamp.location = (-10, 3, 8)
    lamp.rotation_euler = (SEED - lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(lamp)

    world = bpy.data.worlds.new("room")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    way = nodes.new("ShaderNodeTexCoord")
    axis = nodes.new("ShaderNodeSeparateXYZ")
    ramp = nodes.new("ShaderNodeValToRGB")
    stops = ramp.color_ramp.elements
    stops[0].position, stops[0].color = 0.25, (0.05, 0.07, 0.09, 1)
    stops[1].position, stops[1].color = 0.30, (0.50, 0.56, 0.60, 1)
    links.new(way.outputs["Generated"], axis.inputs["Vector"])
    links.new(axis.outputs["Z"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], nodes["Background"].inputs["Color"])


def camera() -> bpy.types.Object:
    data = bpy.data.cameras.new("camera")
    data.lens, data.sensor_width = LENS, 36
    data.dof.aperture_fstop = 1.5
    eye = bpy.data.objects.new("camera", data)
    bpy.context.collection.objects.link(eye)
    bpy.context.scene.camera = eye
    return eye


def aim(eye: bpy.types.Object, frame: int) -> None:
    if frame >= CUT:
        eye.data.dof.use_dof = False
        eye.location, eye.rotation_euler = (0, 0, ABOVE), (0, 0, 0)
        return
    turn = SWAY * (frame / (CUT - 1) - 0.5)
    spin = Euler((0, 0, turn)).to_matrix()
    eye.data.dof.use_dof = True
    eye.data.dof.focus_distance = 4.35
    eye.location = spin @ OBLIQUE
    eye.rotation_euler = (math.pi / 2 - PITCH, 0, turn - YAW)


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = SIDE
    render.resolution_percentage = percent
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    render.use_persistent_data = True
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.55


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("media/dla-shots"))
    parser.add_argument("--frames", type=int, nargs="*", default=range(STOP))
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--percent", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    with np.load(args.runs) as runs:
        sites = runs["sites"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    stage()
    eye, material, shown = camera(), copper(), None
    for frame in args.frames:
        path = (args.out / f"{frame:04d}.png").resolve()
        if path.exists():
            continue
        count = arrived(frame, len(sites))
        if count != shown:
            beads(sites, count, material)
            shown = count
        aim(eye, frame)
        bpy.context.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

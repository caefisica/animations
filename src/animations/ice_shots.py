"""Cycles frames of the freezing water, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/ice_shots.py -- --out FOLDER

Lengths are in ångströms. The ice grows up the page and the eye looks down
the channels of the crystal.
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations.ice_order import CUBIC, REACH, nearest

FRAMES = 960
WIDTHS = (34, 63)  # width of the page before and after the eye pulls back
PULLED = 806  # frame where the eye stops
HEIGHTS = (3, 19)  # of the eye above the first front, before and after
LENS = 0.126  # page width over the distance of the eye
CALM = 8  # frames over which a frozen molecule is averaged
FRESH = 50  # saved frames that new ice stays bright
OXYGEN, HYDROGEN, ROD = 0.88, 0.5, 0.72  # radii
FROZEN_OXYGEN, FROZEN_HYDROGEN = 1.08, 0.78
WATER, PROTON = (0.06, 0.115, 0.2), (0.42, 0.42, 0.45)
ICE, FROZEN_PROTON = (0.365, 0.43, 0.475), (0.4, 0.43, 0.455)
BLUE = (0.09, 0.21, 0.38)  # water that the ice around it lights
NEW_ICE = (0.62, 0.68, 0.7)
BACKDROP = (0.29, 0.33, 0.37)
SIDES = 12


def eased(values: np.ndarray, reach: int) -> np.ndarray:
    """A Gaussian mean along the first axis, which is time."""
    span = 3 * reach
    weights = np.exp(-0.5 * (np.arange(-span, span + 1) / reach) ** 2)
    total = np.zeros(values.shape, np.float32)
    last = len(values) - 1
    for lag, weight in zip(
        range(-span, span + 1), weights / weights.sum(), strict=True
    ):
        total += weight * values[np.clip(np.arange(last + 1) + lag, 0, last)]
    return total


class Run:
    """The 250 K run, with the thermal jitter of the ice averaged out."""

    def __init__(self, folder: Path, growth: str = "growth-250.npz") -> None:
        with np.load(folder / "ice-250.npz") as data:
            paths, boxes = data["paths"], data["boxes"]
        with np.load(folder / growth) as data:
            kinds, shift = data["kinds"], data["shift"]
        self.boxes = boxes
        places = paths[:, :, 0] / boxes[:, None] + shift[:, None]
        jumps = np.diff(places, axis=0)
        places[1:] -= np.cumsum(np.round(jumps), axis=0)
        self.arms = (paths[:, :, 1:] - paths[:, :, :1]).astype(np.float32)
        self.solid = eased((kinds >= CUBIC).astype(np.float32), 5)
        self.places = places.astype(np.float32)
        self.calm_places = eased(self.places, CALM)
        self.calm_arms = eased(self.arms, CALM)
        self.front = self.lower_front()

    def lower_front(self) -> float:
        """Height in the box where the liquid starts, and its middle after it."""
        height = self.places[0, :, 2] % 1
        wet = np.histogram(height[self.solid[0] < 0.5], 60, (0, 1))[0]
        return np.flatnonzero(wet > wet.max() / 2)[0] / 60

    def at(self, frame: int) -> tuple[np.ndarray, ...]:
        """Oxygens, arms to the hydrogens, share of ice, how new it is, the box."""
        now = round(frame * (len(self.places) - 1) / (FRAMES - 1))
        box, solid = self.boxes[now], self.solid[now]
        share = np.clip(2 * solid - 0.5, 0, 1)[:, None]
        places = self.places[now] + share * (self.calm_places[now] - self.places[now])
        arms = self.arms[now] + share[..., None] * (
            self.calm_arms[now] - self.arms[now]
        )
        places = (places % 1) * box
        fresh = np.clip(solid - self.solid[max(now - FRESH, 0)], 0, 1)
        return places, arms, solid, fresh, box


def beside(height: np.ndarray, solid: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Share of ice around each height, over an eighth of the box."""
    bins = np.linspace(0, 1, 41)
    slot = np.clip((height / box[2] * 40).astype(int), 0, 39)
    count = np.bincount(slot, minlength=40)
    share = np.bincount(slot, solid, 40) / np.maximum(count, 1)
    share = sum(np.roll(share, lag) for lag in range(-2, 3)) / 5
    return np.interp(height / box[2], (bins[1:] + bins[:-1]) / 2, share, period=1)


def eased_time(frame: int) -> float:
    time = min(frame / PULLED, 1)
    return time**3 * (10 - 15 * time + 6 * time**2)


def copies(places: np.ndarray, box: np.ndarray, eye: np.ndarray, size: np.ndarray):
    """Every periodic image of the molecules inside the page."""
    for across in (-1, 0, 1):
        for up in (-1, 0, 1):
            step = np.array((across, -0.5, up)) * box
            spots = places + step
            off = np.abs(spots[:, [0, 2]] - eye) < size
            yield np.flatnonzero(off.all(1)), step


def surface(name: str) -> bpy.types.Material:
    """Reads its colour and its share of ice from the geometry."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    skin = nodes["Principled BSDF"].inputs
    tint = nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "tint"
    links.new(tint.outputs["Color"], skin["Base Color"])
    links.new(tint.outputs["Color"], skin["Emission Color"])
    frozen = nodes.new("ShaderNodeAttribute")
    frozen.attribute_name = "frozen"
    glow = nodes.new("ShaderNodeMath")
    glow.operation = "MULTIPLY_ADD"
    glow.inputs[1].default_value = 0.5
    glow.inputs[2].default_value = 0.1
    links.new(frozen.outputs["Fac"], glow.inputs[0])
    links.new(glow.outputs[0], skin["Emission Strength"])
    skin["Roughness"].default_value = 0.42
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 1.1
    grain.inputs["Detail"].default_value = 1
    place = nodes.new("ShaderNodeNewGeometry")
    links.new(place.outputs["Position"], grain.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.6
    links.new(grain.outputs[0], bump.inputs["Height"])
    links.new(frozen.outputs["Fac"], bump.inputs["Strength"])
    links.new(bump.outputs["Normal"], skin["Normal"])
    return material


def cloud(material: bpy.types.Material) -> bpy.types.Object:
    """A mesh whose vertices Cycles draws as perfect spheres."""
    thing = bpy.data.objects.new("atoms", bpy.data.meshes.new("atoms"))
    bpy.context.collection.objects.link(thing)
    tree = bpy.data.node_groups.new("spheres", "GeometryNodeTree")
    tree.interface.new_socket(
        "Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    tree.interface.new_socket(
        "Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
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


def attribute(mesh: bpy.types.Mesh, name: str, kind: str, values: np.ndarray) -> None:
    field = "color" if kind == "FLOAT_COLOR" else "value"
    values = np.asarray(values, np.float32)
    mesh.attributes.new(name, kind, "POINT").data.foreach_set(field, values.ravel())


def opaque(colours: np.ndarray) -> np.ndarray:
    return np.c_[colours, np.ones(len(colours))]


def fill(thing: bpy.types.Object, spots, sizes, tints, frozen) -> None:
    mesh = thing.data
    mesh.clear_geometry()
    mesh.vertices.add(len(spots))
    mesh.vertices.foreach_set("co", np.asarray(spots, np.float32).ravel())
    attribute(mesh, "size", "FLOAT", sizes)
    attribute(mesh, "tint", "FLOAT_COLOR", opaque(tints))
    attribute(mesh, "frozen", "FLOAT", frozen)
    mesh.update()


def rods(thing: bpy.types.Object, starts, ways, sizes, frozen) -> None:
    """Open cylinders, one for each bond of the ice."""
    mesh = thing.data
    mesh.clear_geometry()
    count = len(starts)
    if not count:
        return
    along = ways / np.linalg.norm(ways, axis=1, keepdims=True)
    helper = np.where(np.abs(along[:, 2:]) < 0.9, (0, 0, 1), (1, 0, 0))
    side = np.cross(along, helper)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    other = np.cross(along, side)
    turn = 2 * np.pi * np.arange(SIDES) / SIDES
    ring = (
        side[:, None] * np.cos(turn)[:, None] + other[:, None] * np.sin(turn)[:, None]
    )
    ring *= sizes[:, None, None]
    spots = np.stack([starts[:, None] + ring, (starts + ways)[:, None] + ring], 1)
    mesh.vertices.add(2 * SIDES * count)
    mesh.vertices.foreach_set("co", spots.astype(np.float32).ravel())
    first = np.arange(SIDES)
    nxt = (first + 1) % SIDES
    quad = np.stack([first, nxt, nxt + SIDES, first + SIDES], 1)
    corners = quad[None] + 2 * SIDES * np.arange(count)[:, None, None]
    mesh.loops.add(corners.size)
    mesh.loops.foreach_set("vertex_index", corners.astype(np.int32).ravel())
    mesh.polygons.add(SIDES * count)
    mesh.polygons.foreach_set(
        "loop_start", np.arange(0, corners.size, 4, dtype=np.int32)
    )
    attribute(mesh, "tint", "FLOAT_COLOR", opaque(np.tile(ICE, (2 * SIDES * count, 1))))
    attribute(mesh, "frozen", "FLOAT", np.repeat(frozen, 2 * SIDES))
    mesh.update()
    mesh.shade_smooth()


def sun(name: str, toward: tuple, power: float, colour: tuple, soft: float) -> None:
    data = bpy.data.lights.new(name, "SUN")
    data.energy, data.color, data.angle = power, colour, math.radians(soft)
    thing = bpy.data.objects.new(name, data)
    thing.rotation_euler = Vector(toward).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(thing)


def stage() -> bpy.types.Object:
    scene = bpy.context.scene
    sun("key", (0.35, 1, -0.6), 1.1, (1.0, 0.98, 0.95), 25)
    sun("rim", (-0.2, -1, -0.45), 5, (0.75, 0.9, 1.0), 6)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    room = nodes["Background"]
    room.inputs["Color"].default_value = (0.5, 0.68, 0.9, 1)
    room.inputs["Strength"].default_value = 0.55
    wall = nodes.new("ShaderNodeBackground")
    wall.inputs["Color"].default_value = (*BACKDROP, 1)
    seen, mix = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMixShader")
    links.new(seen.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(room.outputs[0], mix.inputs[1])
    links.new(wall.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["World Output"].inputs["Surface"])
    data = bpy.data.cameras.new("camera")
    data.sensor_fit, data.clip_end = "HORIZONTAL", 5000
    data.angle = 2 * math.atan(LENS / 2)
    eye = bpy.data.objects.new("camera", data)
    eye.rotation_euler = (math.pi / 2, 0, 0)
    scene.collection.objects.link(eye)
    scene.camera = eye
    return eye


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


def mixed(start, end, share: np.ndarray) -> np.ndarray:
    return np.array(start) + share[:, None] * (np.array(end) - np.array(start))


def pose(run: Run, frame: int, eye, atoms, bonds) -> None:
    places, arms, solid, fresh, box = run.at(frame)
    names, reach = nearest(places, box)
    places, arms, box, reach = 10 * places, 10 * arms, 10 * box, 10 * reach
    time = eased_time(frame)
    width = WIDTHS[0] + time * (WIDTHS[1] - WIDTHS[0])
    height = HEIGHTS[0] + time * (HEIGHTS[1] - HEIGHTS[0])
    centre = np.array((box[0] / 2, run.front * box[2] + height))
    eye.location = (centre[0], -box[1] / 2 - width / LENS, centre[1])
    size = np.array((0.5, 0.5 * 16 / 9)) * width * (1 + LENS * box[1] / width) + 3

    share = np.clip(1.6 * solid - 0.3, 0, 1)
    water = mixed(WATER, BLUE, np.clip(2 * beside(places[:, 2], solid, box), 0, 1))
    ice_tint = mixed(ICE, NEW_ICE, fresh)
    strength = np.minimum(share[:, None], share[names])
    near = np.linalg.norm(reach, axis=-1) < 10 * REACH
    ends = np.arange(len(names))[:, None]
    mutual = (names[names] == ends[..., None]).any(-1)
    depth = places[:, 1:2] + reach[..., 1]
    inside = (depth > 0) & (depth < box[1])
    kept = inside & near & (strength > 0.05) & ((ends < names) | ~mutual)
    body, slot = np.nonzero(kept)

    spots, sizes, tints, frozen, starts, picked = [], [], [], [], [], []
    for which, step in copies(places, box, centre, size):
        middle = places[which] + step
        ice = share[which]
        for spot, small, large, wet, dry in (
            (middle, OXYGEN, FROZEN_OXYGEN, water[which], ice_tint[which]),
            (middle + arms[which, 0], HYDROGEN, FROZEN_HYDROGEN, PROTON, FROZEN_PROTON),
            (middle + arms[which, 1], HYDROGEN, FROZEN_HYDROGEN, PROTON, FROZEN_PROTON),
        ):
            spots.append(spot)
            sizes.append(small + ice * (large - small))
            tints.append(mixed(wet, dry, ice))
            frozen.append(ice)
        chosen = np.flatnonzero(np.isin(body, which))
        starts.append(places[body[chosen]] + step)
        picked.append(chosen)
    fill(atoms, *(np.concatenate(part) for part in (spots, sizes, tints, frozen)))
    chosen = np.concatenate(picked)
    held = strength[body, slot][chosen]
    rods(
        bonds,
        np.concatenate(starts),
        reach[body, slot][chosen],
        ROD * np.sqrt(held),
        held,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("media/ice"))
    parser.add_argument("--growth", default="growth-250.npz")
    parser.add_argument("--out", type=Path, default=Path("media/ice-shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    if args.gpu:
        use_gpu()
    eye = stage()
    skin = surface("water")
    atoms = cloud(skin)
    bonds = bpy.data.objects.new("bonds", bpy.data.meshes.new("bonds"))
    bonds.data.materials.append(skin)
    bpy.context.collection.objects.link(bonds)
    run = Run(args.data, args.growth)
    for frame in args.frames or range(FRAMES):
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        pose(run, frame, eye, atoms, bonds)
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

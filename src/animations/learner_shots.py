"""Cycles frames of the energy as a landscape, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/learner_shots.py -- --out FOLDER

φ and ψ go from -1 to 1 and the height is proportional to the energy.
"""

import argparse
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parents[1]))

from animations import learner_data as data
from animations.marks import smooth

LOW, HIGH = 0.0033, 0.0105  # of 1 kJ/mol, before and in the cut
FLOOR = -0.013
MESH = 361  # points along each angle
LENS = 1.4355  # over the width of the picture
SIZE = 1008, 752
# Turn, tilt and distance of the eye, then the point it looks at, by frame.
FIRST = (
    (2500, 179, 84, 4.5, 0, 0, 0.02),
    (2530, 163, 77, 4.5, 0, 0, 0.02),
    (2540, 150, 71, 4.5, 0, 0, 0.02),
    (2550, 111, 65, 4.3, 0, 0, 0.02),
    (2560, 68, 62, 4.15, 0, 0, 0.02),
    (2580, 40, 58, 4.0, 0, 0, 0.02),
    (2600, 31.9, 54, 4.0, 0, 0, 0.02),
    (2640, 28.9, 38, 4.3, 0, 0, 0.02),
    (2680, 26.4, 37.8, 4.29, 0, 0, 0.02),
    (2700, 23.3, 38, 4.28, 0, 0, 0.02),
    (2720, 19.5, 37.9, 4.24, 0, 0, 0.02),
    (2760, 12.6, 37.3, 4.21, 0, 0, 0.02),
    (2780, 9.2, 36.9, 4.21, 0, 0, 0.02),
    (2800, 7.8, 36.8, 4.21, 0, 0, 0.02),
)
SECOND = (
    (4795, 7.8, 36.8, 4.2, 0, 0, 0.02),
    (4820, 17, 34, 3.6, 0, 0, 0.05),
    (4830, 29, 34, 3.1, 0, 0, 0.06),
    (4840, 45, 33, 2.8, 0, 0, 0.1),
    (4850, 60, 32, 2.75, 0, 0, 0.12),
    (4860, 72, 24, 2.9, 0.04, -0.03, 0.18),
    (4870, 77, 14, 3.35, 0.08, -0.06, 0.24),
    (4885, 80, 12, 3.7, 0.1, -0.08, 0.27),
    (4900, 80, 12, 3.8, 0.1, -0.08, 0.27),
    (5060, 80, 12, 3.8, 0.1, -0.08, 0.27),
    (5140, 80, 11, 3.9, 0.1, -0.08, 0.36),
    (5190, 80, 11, 3.9, 0.1, -0.08, 0.36),
)
SPANS = (range(2500, 2801), range(4795, 4901), range(5015, 5191))
CELLS, SPOT = (2655, 2745), (2722, 2744)  # when each mark comes
GROWTH, CUT, CHANGE = (4834, 4889), (4836, 4887), (5015, 5155)
ROCK = 0.6, 0.605, 0.59
WALL, FACE = (0.21, 0.21, 0.21), (0.76, 0.76, 0.75)
BLUE, RED = (0.1, 0.18, 0.37), (0.46, 0.06, 0.045)
PIXELS = 2880  # of the marks, along each angle


def eased(keys: tuple, frame: int) -> np.ndarray:
    """The keys joined by straight lines and then blurred over a third of a second."""
    table = np.array(keys, float)
    reach = np.arange(-6, 7)
    weights = np.cos(reach / 7 * np.pi / 2) ** 2
    at = np.interp(frame + reach[:, None], table[:, 0], np.arange(len(table)))
    low = np.minimum(at.astype(int), len(table) - 2)
    points = table[low, 1:] + (at - low)[..., None] * (
        table[low + 1, 1:] - table[low, 1:]
    )
    return (weights[:, None] * points[:, 0]).sum(0) / weights.sum()


def share(frame: float, span: tuple[int, int]) -> float:
    return smooth((frame - span[0]) / (span[1] - span[0]))


def marks() -> bpy.types.Image:
    """Red: a shape the molecule took. Green: a cell it entered. Blue: C7ax."""
    picture = np.zeros((PIXELS, PIXELS, 4), np.float32)
    picture[..., 3] = 1
    cell = PIXELS // 72
    turns = np.rint((data.turns() + 180) / 360 * PIXELS).astype(int)
    for down in range(5):
        for along in range(5):
            spots = (turns + (down, along)) % PIXELS
            picture[spots[:, 1], spots[:, 0], 0] = 1
    for k, cells in enumerate((data.seen(), data.pit()), 1):
        full = np.kron(cells.T, np.ones((cell, cell)))
        picture[..., k] = np.roll(full, -cell // 2, (0, 1))
    image = bpy.data.images.new("marks", PIXELS, PIXELS, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(picture.ravel())
    image.update()
    return image


def skin() -> tuple[bpy.types.Material, dict[str, bpy.types.Node]]:
    """The rock with its marks, and the two nodes that bring them in."""
    material = bpy.data.materials.new("rock")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    finish = nodes["Principled BSDF"].inputs
    finish["Roughness"].default_value = 0.55
    finish["Specular IOR Level"].default_value = 0.25
    place = nodes.new("ShaderNodeNewGeometry")
    onto = nodes.new("ShaderNodeMapping")
    onto.inputs["Location"].default_value = (0.5, 0.5, 0)
    onto.inputs["Scale"].default_value = (0.5, 0.5, 1)
    links.new(place.outputs["Position"], onto.inputs["Vector"])
    picture = nodes.new("ShaderNodeTexImage")
    picture.image, picture.interpolation = marks(), "Closest"
    links.new(onto.outputs["Vector"], picture.inputs["Vector"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(picture.outputs["Color"], split.inputs["Color"])

    def times(source, factor: float):
        node = nodes.new("ShaderNodeMath")
        node.operation = "MULTIPLY"
        node.inputs[1].default_value = factor
        links.new(source, node.inputs[0])
        return node

    cells, spot = times(split.outputs["Green"], 0), times(split.outputs["Blue"], 0)
    visited = nodes.new("ShaderNodeMath")
    visited.operation = "MAXIMUM"
    links.new(split.outputs["Red"], visited.inputs[0])
    links.new(cells.outputs[0], visited.inputs[1])
    before = None
    for amount, colour in ((visited, BLUE), (spot, RED)):
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs["Color1"].default_value = (*ROCK, 1)
        mix.inputs["Color2"].default_value = (*colour, 1)
        links.new(amount.outputs[0], mix.inputs["Fac"])
        if before:
            links.new(before.outputs[0], mix.inputs["Color1"])
        before = mix
    links.new(before.outputs[0], finish["Base Color"])
    return material, {"cells": cells, "spot": spot}


def plain(colour: tuple) -> bpy.types.Material:
    material = bpy.data.materials.new("face")
    material.use_nodes = True
    finish = material.node_tree.nodes["Principled BSDF"].inputs
    finish["Base Color"].default_value = (*colour, 1)
    finish["Roughness"].default_value = 0.9
    finish["Specular IOR Level"].default_value = 0
    return material


def block(heights: np.ndarray) -> bmesh.types.BMesh:
    """The ground over its square, with walls down to a flat base."""
    side = np.linspace(-1, 1, MESH)
    x, y = np.meshgrid(side, side, indexing="ij")
    top = np.stack([x, y, heights], -1).reshape(-1, 3)
    index = np.arange(MESH**2).reshape(MESH, MESH)
    corners = (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:])
    quads = np.stack(corners, -1).reshape(-1, 4)
    rim = np.r_[index[:-1, 0], index[-1, :-1], index[:0:-1, -1], index[0, :0:-1]]
    foot = top[rim] * (1, 1, 0) + (0, 0, FLOOR)
    low = MESH**2 + np.arange(len(rim))
    walls = np.stack([low, np.roll(low, -1), np.roll(rim, -1), rim], -1)
    mesh = bpy.data.meshes.new("block")
    faces = [*quads.tolist(), *walls.tolist(), low[::-1].tolist()]
    mesh.from_pydata(np.r_[top, foot].tolist(), [], faces)
    kinds = np.ones(len(faces), np.int32)
    kinds[: len(quads)] = 0
    mesh.polygons.foreach_set("material_index", kinds)
    mesh.polygons.foreach_set("use_smooth", kinds == 0)
    solid = bmesh.new()
    solid.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    return solid


def opened(solid: bmesh.types.BMesh, reach: float) -> None:
    """Take away what lies on the near side of the plane through both wells."""
    at, normal = data.section()
    edge = Vector((*(at / 180 + reach * normal), 0))
    parts = [*solid.verts, *solid.edges, *solid.faces]
    made = bmesh.ops.bisect_plane(
        solid, geom=parts, plane_co=edge, plane_no=(*normal, 0), clear_outer=True
    )
    rim = [part for part in made["geom_cut"] if isinstance(part, bmesh.types.BMEdge)]
    if rim:
        for face in bmesh.ops.edgenet_fill(solid, edges=rim)["faces"]:
            face.material_index, face.smooth = 2, False


def stage() -> bpy.types.Object:
    scene = bpy.context.scene
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.angle = 2.6, math.radians(20)
    sun = bpy.data.objects.new("sun", light)
    sun.rotation_euler = Vector((0.1, 1, -0.85)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("room")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.42
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, FLOOR - 0.0002))
    bpy.context.object.is_shadow_catcher = True
    lens = bpy.data.cameras.new("eye")
    lens.sensor_fit, lens.lens = "HORIZONTAL", LENS * lens.sensor_width
    lens.shift_y = 0.045
    eye = bpy.data.objects.new("eye", lens)
    scene.collection.objects.link(eye)
    scene.camera = eye
    return eye


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = SIZE
    render.resolution_percentage = percent
    render.film_transparent = True
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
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


def aim(eye: bpy.types.Object, frame: int) -> None:
    keys = FIRST if frame < 4000 else SECOND
    turn, tilt, away, *at = eased(keys, frame).tolist()
    turn, tilt = math.radians(turn), math.radians(tilt)
    flat = math.cos(tilt)
    back = Vector((flat * math.cos(turn), flat * math.sin(turn), math.sin(tilt)))
    right = Vector((-math.sin(turn), math.cos(turn), 0))
    place = Vector(at) + away * back
    axes = Matrix((right, back.cross(right), back)).transposed().to_4x4()
    eye.matrix_world = Matrix.Translation(place) @ axes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/learner/shots"))
    parser.add_argument("--frames", type=int, nargs="*")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    settings(args.samples, args.percent)
    if args.gpu:
        use_gpu()
    eye = stage()
    rock, knobs = skin()
    ground = bpy.data.objects.new("ground", bpy.data.meshes.new("ground"))
    ground.data.materials.append(rock)
    for colour in (WALL, FACE):
        ground.data.materials.append(plain(colour))
    bpy.context.collection.objects.link(ground)
    truth, belief = data.grounds(MESH)
    for frame in args.frames or [frame for span in SPANS for frame in span]:
        file = (args.out / f"{frame:04d}.png").resolve()
        if file.exists():
            continue
        height = LOW + share(frame, GROWTH) * (HIGH - LOW)
        solid = block(height * (truth + share(frame, CHANGE) * (belief - truth)))
        if frame > CUT[0]:
            opened(solid, 1.5 * (1 - share(frame, CUT)))
        solid.to_mesh(ground.data)
        solid.free()
        knobs["cells"].inputs[1].default_value = 0.88 * share(frame, CELLS)
        knobs["spot"].inputs[1].default_value = 0.9 * share(frame, SPOT)
        aim(eye, frame)
        bpy.context.scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

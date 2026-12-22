"""Cycles frames of the swinging pendulum, run inside Blender 5.3.

blender -b --factory-startup -P src/animations/pinn_shots.py
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# Whole page until the picture has shrunk into its box.
PAGE, BOX = range(184), range(184, 360)
PAGE_SIDE, BOX_SIDE = 1080, 690  # pixels
FPS = 30
QUICK = 1.6  # times real speed while the picture fills the page
SLOW = range(140, 171)  # frames that ease to real speed
START, RATIO = 1.0, 9.81  # rad and g/L in 1/s²

WIDTH = 1.828  # rod lengths across the picture
CENTRE = Vector((0, 0, -0.567))  # the pivot is the origin
FAR, TURN = 6.0, math.radians(-9)  # camera, a little to the left
BALL, ROD, THREAD = 0.0695, 0.0028, 0.0021  # radii
GHOSTS = 9
WALL = ((0.0, (0.315, 0.375, 0.39)), (1.0, (0.1, 0.15, 0.185)))


def angle(time: float) -> float:
    """Exact swing from rest, by small Runge-Kutta steps."""

    def slope(at: float, speed: float) -> tuple[float, float]:
        return speed, -RATIO * math.sin(at)

    steps = max(1, math.ceil(time / 0.004))
    step = time / steps
    at, speed = START, 0.0
    for _ in range(steps):
        a = slope(at, speed)
        b = slope(at + step / 2 * a[0], speed + step / 2 * a[1])
        c = slope(at + step / 2 * b[0], speed + step / 2 * b[1])
        d = slope(at + step * c[0], speed + step * c[1])
        at += step / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        speed += step / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
    return at


def period() -> float:
    """From the arithmetic-geometric mean."""
    a, b = 1.0, math.cos(START / 2)
    while a - b > 1e-12:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return 2 * math.pi / math.sqrt(RATIO) / a


def clock(frame: int) -> float:
    """Pendulum time in s, quick at first and real afterwards."""
    ease = min(max(frame - SLOW.start, 0), SLOW.stop - 1 - SLOW.start)
    late = max(frame - SLOW.stop + 1, 0)
    span = SLOW.stop - 1 - SLOW.start
    eased = QUICK * ease - (QUICK - 1) * ease**2 / (2 * span)
    return (QUICK * min(frame, SLOW.start) + eased + late) / FPS


def metal(
    name: str, colour: tuple[float, float, float], rough: float, share: float = 1
):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    surface = material.node_tree.nodes["Principled BSDF"].inputs
    surface["Base Color"].default_value = (*colour, 1)
    surface["Metallic"].default_value = share
    surface["Roughness"].default_value = rough
    return material


def ghostly(material, share: float):
    """Let the wall through, and with it the far side of the ball."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = share
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    links.new(nodes["Principled BSDF"].outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
    return material


def haze(name: str, colour: tuple[float, float, float], share: float):
    """An even, unlit tone that lets the wall through."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    tone = nodes.new("ShaderNodeEmission")
    tone.inputs["Color"].default_value = (*colour, 1)
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = share
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    links.new(tone.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
    return material


def wall() -> None:
    """Bright behind the pendulum and dark in the corners."""
    bpy.ops.mesh.primitive_plane_add(
        size=12, location=(0, 1.2, 0), rotation=(math.pi / 2, 0, 0)
    )
    thing = bpy.context.object
    material = bpy.data.materials.new("wall")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    where = nodes.new("ShaderNodeNewGeometry")
    reach = nodes.new("ShaderNodeVectorMath")
    reach.operation = "DISTANCE"
    reach.inputs[1].default_value = (-0.05, 1.2, -0.36)
    spread = nodes.new("ShaderNodeMapRange")
    spread.interpolation_type = "SMOOTHSTEP"
    spread.inputs["From Max"].default_value = 1.95
    ramp = nodes.new("ShaderNodeValToRGB")
    for stop, (at, colour) in zip(ramp.color_ramp.elements, WALL, strict=True):
        stop.position, stop.color = at, (*colour, 1)
    glow = nodes.new("ShaderNodeEmission")
    links.new(where.outputs["Position"], reach.inputs[0])
    links.new(reach.outputs["Value"], spread.inputs["Value"])
    links.new(spread.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], glow.inputs["Color"])
    links.new(glow.outputs[0], nodes["Material Output"].inputs["Surface"])
    thing.data.materials.append(material)


def lamp(
    name: str,
    at: Vector,
    size: float,
    power: float,
    colour: tuple[float, ...],
    roll: float = 0,
) -> None:
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.size, data.energy, data.color = "SQUARE", size, power, colour
    thing = bpy.data.objects.new(name, data)
    thing.location = at
    thing.rotation_euler = (CENTRE - at).to_track_quat("-Z", "Y").to_euler()
    thing.rotation_euler.rotate_axis("Z", math.radians(roll))
    bpy.context.collection.objects.link(thing)


def stage() -> None:
    wall()
    warm = (1.0, 0.86, 0.66)
    lamp("window", Vector((-1.7, -3.6, 1.9)), 4.0, 190, warm, 15)
    lamp("above", Vector((0.5, 0.9, 3.0)), 2.6, 100, (1.0, 0.93, 0.82))
    lamp("below", Vector((-0.5, 0.9, -4.1)), 2.6, 100, (1.0, 0.93, 0.82))
    world = bpy.data.worlds.new("room")
    bpy.context.scene.world = world
    world.use_nodes = True
    room = world.node_tree.nodes["Background"].inputs
    room["Color"].default_value = (0.5, 0.52, 0.52, 1)
    room["Strength"].default_value = 0.45

    bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.011, 0.075, 0.029))
    block = bpy.context.object
    block.scale = (0.23, 0.1, 0.146)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    edge = block.modifiers.new("edge", "BEVEL")
    edge.width, edge.segments = 0.012, 4
    block.data.materials.append(metal("steel", (0.55, 0.62, 0.7), 0.28, 0.6))


def pendulum(name: str, ball, rod, radius: float) -> bpy.types.Object:
    """Hangs straight down from the origin; turn it about y."""
    pivot = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(pivot)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=96, ring_count=48, radius=BALL, location=(0, 0, -1)
    )
    sphere = bpy.context.object
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=24, radius=radius, depth=1 - BALL, location=(0, 0, (BALL - 1) / 2)
    )
    bar = bpy.context.object
    for thing, material in ((sphere, ball), (bar, rod)):
        thing.data.shade_smooth()
        thing.data.materials.append(material)
        thing.parent = pivot
    return pivot


def hang(pivot: bpy.types.Object, turn: float) -> None:
    pivot.rotation_euler = (0, -turn, 0)


def camera() -> None:
    data = bpy.data.cameras.new("camera")
    data.angle = 2 * math.atan(WIDTH / 2 / FAR)
    eye = bpy.data.objects.new("camera", data)
    out = Vector((math.sin(TURN), -math.cos(TURN), 0))
    eye.location = CENTRE + FAR * out
    eye.rotation_euler = (math.pi / 2, 0, TURN)
    bpy.context.collection.objects.link(eye)
    bpy.context.scene.camera = eye


def settings(samples: int, percent: int) -> None:
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_percentage = percent
    render.image_settings.media_type = "IMAGE"
    render.image_settings.file_format = "PNG"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 16
    scene.cycles.transparent_max_bounces = 32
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
    parser.add_argument("--out", type=Path, default=Path("media/pinn-shots"))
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
    camera()
    clear = ghostly(metal("ghost", (0.72, 0.62, 0.5), 0.06), 0.3)
    thread = haze("thread", (0.62, 0.65, 0.66), 0.21)
    for index in range(GHOSTS):
        ghost = pendulum(f"ghost {index}", clear, thread, THREAD)
        hang(ghost, angle(period() / 2 * index / (GHOSTS - 1)))
    swing = pendulum(
        "swing",
        metal("gold", (0.37, 0.27, 0.11), 0.17),
        metal("dark", (0.05, 0.06, 0.07), 0.35),
        ROD,
    )
    swing.location.y = -0.02  # in front of a ghost at the same angle
    for frame in args.frames:
        path = (args.out / f"{frame:04d}.png").resolve()
        if path.exists():
            continue
        hang(swing, angle(clock(frame)))
        render = bpy.context.scene.render
        render.resolution_x = render.resolution_y = (
            PAGE_SIDE if frame in PAGE else BOX_SIDE
        )
        render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

"""Render the electron gas reel: `python -m animations.electron_gas [--out DIR]`."""

import argparse
from collections.abc import Iterator, Sequence
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from PIL import Image

from animations import drude_sim, metals, palette, typeset
from animations import electron_gas_view as view
from animations.marks import circle, curve, rule, shown, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, encode, paint_all

FRAMES = 45 * FPS
FADE, SCENE_FADE = 0.28, 0.45  # seconds, for one caption and for a whole scene
SCENE_ENDS = 18.97, 29.97
CARD = 6.16, 8.02

ELECTRONS, DRAWN = 4000, 60
TAU = 1 / 2.2  # seconds of film between collisions
THERMAL = 1.35  # spacings per second
DRIFT = 0.35  # of the thermal speed
FIELD_ON, FIELD_OFF = 8.5, 19.0
FIELD_AT = 12  # reading of the chart's clock, in tau, when the field starts
SUBSTEPS = 4  # keeps the drift within 1% of e E tau / m
METAL_FRAMES = 30 * FPS

INK, NOTE, GREY = "#111111", "#606060", "#5E5E5E"
RED, BLUE = "#8F2A20", "#1F4E9E"

LEFT, RIGHT, CHART_TOP, BASE = 165, 952, 1282, 1732

COPPER = metals.COPPER_DENSITY
FERMI_T = metals.fermi_energy(COPPER) / metals.K_B
MEASURED_300 = metals.COPPER_GAMMA_MEASURED * 1e-3 * 300  # J / (mol K)
FEWER = metals.drude_heat_capacity() / (metals.sommerfeld_gamma(COPPER) * 0.3)
DENSITIES = {"Na": 2.65e28, "Cu": COPPER, "Mg": 8.61e28, "Al": 18.1e28}  # per m^3


def decimal(value: float, digits: int) -> str:
    """A number inside Typst maths, where a bare comma would add a space."""
    return comma(value, digits).replace(",", '","')


def on_page(second: float, start: float, stop: float) -> float:
    """Opacity of a mark that comes alone and goes alone or with its scene."""
    ramp = SCENE_FADE if stop in SCENE_ENDS else FADE
    return min(shown(second, start, ramp=FADE), smooth((stop - second) / ramp))


def low(
    equation: str, size: float, note: str, y: float = 1581, note_y: float = 1722
) -> str:
    """Words under the scene when it fills the page."""
    return formula(y, size, RED, equation) + level(note_y, 32, NOTE, note)


def high(
    equation: str, size: float, note: str, y: float = 1090, note_y: float = 1208
) -> str:
    """Words between the small scene and the chart."""
    return formula(y, size, RED, equation) + level(note_y, 32, NOTE, note)


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    tau = metals.relaxation_time(COPPER, metals.COPPER_RESISTIVITY)
    slow = metals.thermal_speed(300) * tau * 1e9
    fast = metals.fermi_speed(COPPER) * tau * 1e9
    energies = " · ".join(
        f"{metal} {comma(metals.fermi_energy(n), 1)}" for metal, n in DENSITIES.items()
    )
    e, v = "bold(upright(E))", "bold(upright(v))"
    metal_end, heat_end = SCENE_ENDS
    return [
        (0.66, 3.42, level(1634, 53.5, INK, "*el mar de electrones*")
         + level(1704, 32, NOTE, "en un metal los electrones de valencia se sueltan de sus iones")),
        (3.58, 6.09, level(1634, 52, INK, "Drude (1900): un gas clásico")
         + level(1704, 32, NOTE, "en línea recta entre choques; chocan en promedio cada $tau$")),
        (*CARD, level(942, 98.8, INK, "*El gas de electrones*")
         + level(1026, 65.7, RED, "de Drude a Sommerfeld")),
        (8.44, 12.34, low(f"m (d {v}) / (d t) = -e {e} - (m {v}) / tau", 63,
                        "se enciende el campo: las trayectorias se tuercen")),
        (13.83, 16.39, high(f"chevron.l {v} chevron.r = -(e {e} tau) / m, #h(72pt) sigma = (n e^2 tau) / m", 50.3,
                          f"{ELECTRONS} electrones simulados uno a uno: la deriva llega a $e E tau\\/m$")),
        (16.54, 18.82, high(f'"cobre:" #h(26pt) tau = {decimal(tau * 1e14, 1)} times 10^(-14) "s"', 51.7,
                            f"recorrido libre: {comma(slow, 1)} nm con la velocidad clásica, {fast:.0f} nm con $v_F$", 1125, 1197)),
        (13.64, metal_end, drift_axes()),
        (19.42, 22.18, low("C_v = inline(3 / 2) thin n k_B", 64.8,
                           "equipartición: cada electrón aportaría $3/2 thin k_B$", 1616, 1712)),
        (23.5, 26.8, high(f'C_v = pi^2 / 2 thin n k_B T / T_F, #h(85pt) T_F = {round(FERMI_T, -2):.0f} "K"', 47.2,
                           f"solo se excitan los electrones a $k_B T$ de $E_F$: {FEWER:.0f} veces menos a 300 K")),
        (26.92, 29.82, high(f'"cobre:" #h(26pt) gamma = {decimal(metals.sommerfeld_gamma(COPPER), 2)} "(libres)" #h(20pt) dot.c #h(20pt) '
                           f'{decimal(metals.COPPER_GAMMA_MEASURED, 3)} "medido"', 48,
                           "en mJ/(mol K#super[2]): el orden de magnitud lo da Sommerfeld, no Drude", 1125, 1197)),
        (23.3, heat_end, heat_axes()),
        (30.42, 34.53, low("psi = L^(-3\\/2) upright(e)^(upright(i) bold(upright(k)) dot.c bold(upright(r))), "
                         "#h(112pt) bold(upright(k)) = (2 pi) / L (n_x, n_y, n_z)", 54,
                         "con condiciones periódicas, los *k* permitidos forman una red")),
        (35.84, 40.31, high("k_F = (3 pi^2 n)^(1\\/3) = (9 pi\\/4)^(1\\/3) thin r_s^(-1)", 45.5,
                           "dos electrones por punto (Pauli): se llena una esfera", 1125, 1197)),
        (40.44, np.inf, high("E_F = (planck^2 k_F^2) / (2 m)", 48.8,
                             f"$E_F$ de electrones libres, en eV: {energies}")),
        (35.64, np.inf, energy_chart()),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        name = "Drude: la conductividad"
    elif second < 30:
        name = "La falla clásica"
    else:
        name = "Sommerfeld: ondas en una caja"
    return level(82, 53, INK, name)


def axes(
    xs: list[tuple[float, str]],
    ys: list[tuple[float, str]],
    x_title: str,
    y_title: str,
    title_at: tuple[float, float] = (67, 1507),
) -> str:
    """Frame, ticks at page positions, and the two titles."""
    return "".join([
        rule(LEFT, CHART_TOP, LEFT, BASE, INK, 2),
        rule(LEFT, BASE, RIGHT, BASE, INK, 2),
        *(rule(x, BASE, x, BASE + 8, INK, 2) for x, _ in xs),
        *(level(1765, 27, INK, name, x=x) for x, name in xs),
        *(rule(LEFT - 8, y, LEFT, y, INK, 2) for y, _ in ys),
        *(level(y + 9, 27, INK, name, x=LEFT - 14, align="right") for y, name in ys),
        level(1810, 36, INK, f"*{x_title}*", x=(LEFT + RIGHT) / 2),
        (f"#place(top + left, dx: {title_at[0] - 600}pt, dy: {title_at[1] - 600}pt, box(width: 1200pt, "
        "height: 1200pt, align(center + horizon, rotate(-90deg, "
        f'text(size: 36pt, fill: rgb("{INK}"))[*{y_title}*]))))\n'),
    ])  # fmt: skip


def drift_at(clock: np.ndarray | float, speed: np.ndarray | float) -> np.ndarray:
    return np.stack(
        [
            LEFT + np.asarray(clock) / 36 * (RIGHT - LEFT),
            BASE - (np.asarray(speed) + 0.15) / 0.7 * (BASE - CHART_TOP),
        ],
        axis=-1,
    )


def drift_axes() -> str:
    xs = [(drift_at(t, 0)[0], f"{t}") for t in range(0, 36, 5)]
    ys = [(drift_at(0, v / 10)[1], comma(v / 10, 1)) for v in range(-1, 6)]
    on, limit = drift_at(FIELD_AT, DRIFT)
    title = "$bold(chevron.l v_x chevron.r \\/ v_T)$"
    return (
        axes(xs, ys, "$bold(t\\/tau)$", title)
        + curve(np.array([(on, BASE), (on, CHART_TOP)]), BLUE, 1.8, "(3pt, 5pt)")
        + level(1331, 25, BLUE, "campo encendido", x=on + 9, align="left")
        + curve(np.array([(LEFT, limit), (RIGHT, limit)]), INK, 2, "(11pt, 7pt)")
        + level(limit - 26, 31, INK, "$e E tau\\/m$", x=RIGHT - 10, align="right")
    )


def heat_at(kelvin: float, heat: float) -> np.ndarray:
    return np.array([
        LEFT + kelvin / 300 * (RIGHT - LEFT),
        BASE - heat / 14 * (BASE - CHART_TOP),
    ])  # fmt: skip


def heat_axes() -> str:
    xs = [(heat_at(t, 0)[0], f"{t}") for t in range(0, 301, 50)]
    ys = [(heat_at(0, c)[1], f"{c}") for c in range(0, 15, 2)]
    return axes(
        xs, ys, "$bold(T)$ (K)", "$bold(C_v)$ electrónica (J/mol K)", (100, 1507)
    )


def heat_lines(second: float) -> list[tuple[float, str]]:
    """Drude's flat line, then the measured one that barely leaves zero."""
    heat = metals.drude_heat_capacity()
    drude = f"*Drude: $bold(3/2 R) = $ {comma(heat, 1)}*"
    measured = f"*medido: $bold(gamma T)$ ({comma(MEASURED_300, 2)} a 300 K)*"
    parts = []
    if come := smooth((second - 23.52) / 0.8):
        flat = np.array([heat_at(0, heat), heat_at(300, heat)])
        name = level(1303, 31, GREY, drude, x=191, align="left")
        parts.append((come, curve(flat, GREY, 5) + name))
    if come := smooth((second - 24.48) / 1.0):
        drawn = np.array([heat_at(0, 0), heat_at(300 * come, MEASURED_300 * come)])
        parts.append((1, curve(drawn, RED, 6)))
        name = level(1693, 31, RED, measured, x=RIGHT - 28, align="right")
        parts.append((come, name))
    return parts


def energy_at(k: np.ndarray | float) -> np.ndarray:
    """Page position on the parabola, with k in units of k_F."""
    k = np.asarray(k, float)
    middle = (LEFT + RIGHT) / 2
    return np.stack(
        [middle + k / 1.5 * (RIGHT - middle), BASE - k**2 / 2.3 * (BASE - CHART_TOP)],
        axis=-1,
    )


def energy_chart() -> str:
    xs = [
        (energy_at(k)[0], name) for k, name in ((-1, "$-k_F$"), (0, "0"), (1, "$k_F$"))
    ]
    level = energy_at(1)[1]
    marks = [
        axes(xs, [(level, "$E_F$")], "$bold(k)$", "$bold(E = planck^2 k^2 \\/ 2m)$"),
        curve(energy_at(np.linspace(-1.5, 1.5, 121)), "#B4B4B4", 2.6),
        curve(np.array([(LEFT, level), (RIGHT, level)]), INK, 2, "(11pt, 7pt)"),
    ]
    for k in np.arange(-20, 21) / 13.7:
        fill, edge = (RED, INK) if abs(k) <= 1 else (palette.PAPER, "#8E8E8E")
        style = f'fill: rgb("{fill}"), stroke: 1.6pt + rgb("{edge}")'
        marks.append(circle(energy_at(k), 7, style))
    return "".join(marks)


still = lru_cache(maxsize=16)(typeset.layer)


def drift_curve(second: float, drift: np.ndarray) -> str:
    clock = (np.arange(len(drift)) / FPS - FIELD_ON) / TAU + FIELD_AT
    done = (clock >= 0) & (np.arange(len(drift)) <= round(second * FPS))
    return curve(drift_at(clock[done], drift[done]), RED, 3)


def moving(second: float, drift: np.ndarray) -> list[tuple[float, str]]:
    """Marks that change with the frame, as (opacity, marks)."""
    parts = []
    metal_end, heat_end = SCENE_ENDS
    if opacity := on_page(second, 13.64, metal_end):
        parts.append((opacity, drift_curve(second, drift)))
    if opacity := on_page(second, 23.3, heat_end):
        parts += [(opacity * own, marks) for own, marks in heat_lines(second)]
    if second < 19 and (opacity := shown(second, FIELD_ON - 0.1, ramp=SCENE_FADE)):
        camera = view.metal_camera(second)
        y = camera.centre - 3.02 * camera.scale + 17
        parts.append((opacity, level(y, 50, BLUE, "*E*")))
    if (grown := view.states_grown(second)) > 0.02:
        names = [
            level(y + 10 * grown, 40 * grown, "#555555", f"$bold(n_{axis})$", x=x)
            for axis, (x, y) in view.axis_labels(second).items()
        ]
        parts.append((1, "".join(names)))
    return [(opacity, marks) for opacity, marks in parts if marks]


def veil(page: np.ndarray, opacity: float) -> None:
    """A soft white band behind the title."""
    rows = np.arange(1920)
    edge = np.clip(np.minimum(rows - 790, 1115 - rows) / 90, 0, 1)
    cover = 0.86 * opacity * edge * edge * (3 - 2 * edge)
    page += cover[:, None, None] * (view.PAPER - page)


def render(
    path: np.ndarray, drift: np.ndarray, frames: Sequence[int]
) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        page = np.broadcast_to(view.PAPER, (1920, 1080, 3)).copy()
        if frame < METAL_FRAMES:
            recent = path[max(frame - view.TRAIL_FRAMES, 0) : frame + 1]
            field = second < 19 and shown(second, FIELD_ON - 0.05, ramp=SCENE_FADE)
            scene = view.metal(second, recent, field)
        else:
            scene = view.states(second)
        page[view.TOP : view.TOP + view.HEIGHT] = scene
        if opacity := on_page(second, *CARD):
            veil(page, opacity)
        if opacity := shown(second, 8.2, ramp=SCENE_FADE):
            typeset.stamp(page, still(title(second)), opacity)
        for start, stop, marks in cues:
            if opacity := on_page(second, start, stop):
                typeset.stamp(page, still(marks), opacity)
        for opacity, marks in moving(second, drift):
            typeset.stamp(page, typeset.layer(marks), opacity)
        gone = smooth((second - (FRAMES - 1) / FPS + 0.45) / 0.45)
        page += gone * (view.PAPER - page)
        images.append(np.rint(page).astype(np.uint8))
    return images


def electrons() -> tuple[np.ndarray, np.ndarray]:
    """Positions of the drawn electrons and the drift of all, frame by frame."""
    run = drude_sim.simulate(
        ELECTRONS,
        METAL_FRAMES * SUBSTEPS,
        dt=1 / (FPS * SUBSTEPS),
        tau=TAU,
        accel=DRIFT * THERMAL / TAU,
        thermal=THERMAL,
        half_box=2,
        field_on_at=FIELD_ON,
        field_off_at=FIELD_OFF,
    )
    x, y, z = np.moveaxis(run.positions[::SUBSTEPS, :DRAWN], -1, 0)
    # The field of the simulation points along +x and the arrow along -Y.
    return np.stack([y, -x, z], axis=-1), run.drift[::SUBSTEPS] / THERMAL


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(partial(render, *electrons()), frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media"))
    parser.add_argument(
        "--stills", type=int, nargs="*", help="write these frames as PNG instead"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stills:
        for frame, image in zip(args.stills, reel(args.stills), strict=True):
            Image.fromarray(image).save(args.out / f"electron-gas-{frame:04d}.png")
        return
    video = args.out / "electron-gas.mp4"
    encode(reel(range(FRAMES)), video)
    print(video)


if __name__ == "__main__":
    main()

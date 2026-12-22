"""Render the Fermi sphere reel: `python -m animations.fermi [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import fermi_gas, film, kspace, metals
from animations import fermi_view as view
from animations.film import (
    BLUE,
    CARD,
    GREY,
    INK,
    NOTE,
    RED,
    SCENE_ENDS,
    axes,
    decimal,
    high,
    low,
    on_page,
)
from animations.marks import area, circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

CHART = film.Frame()
BARS = film.Frame(left=247, right=922)
HOTTEST = 0.2  # T / T_F
COPPER_T = 300 * metals.K_B / metals.fermi_energy(metals.COPPER_DENSITY)

# Free electrons per m^3: Ashcroft and Mermin, Table 1.1.
DENSITIES = {
    "Li": 4.70e28, "Na": 2.65e28, "K": 1.40e28, "Cu": metals.COPPER_DENSITY,
    "Ag": 5.86e28, "Au": 5.90e28, "Mg": 8.61e28, "Al": 18.1e28,
}  # fmt: skip


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    sphere_end, blur_end = SCENE_ENDS
    copper = metals.fermi_energy(metals.COPPER_DENSITY)
    speed = metals.fermi_speed(metals.COPPER_DENSITY) / 1e6
    kelvin = round(copper / metals.K_B, -2)
    mu = fermi_gas.chemical_potential(HOTTEST)
    return [
        (0.66, 3.42, level(1632, 51, INK, "*Pauli: #h(8pt) dos electrones por estado*")
         + level(1704, 32, NOTE, "uno con espín ↑ y otro con ↓: se llenan de menor a mayor energía")),
        (3.6, 6.06, low("N = 2 (4 pi k_F^3 \\/ 3) / (2 pi \\/ L)^3", 66,
                        "a $T = 0$, los estados llenos forman una esfera")),
        (*CARD, level(942, 88, INK, "*El principio de Pauli*")
         + level(1026, 65.7, RED, "y la esfera de Fermi")),
        (8.42, 11.72, low("k_F = (3 pi^2 n)^(1\\/3), #h(100pt) E_F = (planck^2 k_F^2) / (2 m)", 59,
                          "la superficie de Fermi separa lo lleno de lo vacío")),
        (12.93, sphere_end, bar_axis()),
        (13.27, 15.96, high("v_F = planck k_F \\/ m, #h(90pt) T_F = E_F \\/ k_B", 50,
                            f"cobre: #h(6pt) $E_F = {decimal(copper, 2)}$ eV, $v_F = {decimal(speed, 2)} times 10^6$ m/s, "
                            f"$T_F = {kelvin:.0f}$ K", 1126, 1197)),
        (16.1, 18.82, high("chevron.l E chevron.r = inline(3 / 5) thin E_F", 50,
                           "ni a $T = 0$ se detienen: el mar de Fermi empuja (presión de Pauli)", 1122, 1197)),
        (19.46, 21.46, low("f(E) = 1 / (e^((E - mu) \\/ k_B T) + 1)", 66,
                           "Fermi-Dirac: al subir $T$, la superficie se difumina")),
        (22.62, blur_end, blur_axes()),
        (22.93, 26.46, level(1137, 46, RED, "*solo cambia una franja de ancho $bold(tilde.op k_B T)$*")
         + level(1197, 32, NOTE, "los de adentro no tienen a dónde ir: los estados de arriba están llenos")),
        (26.6, 29.82, high("mu = E_F [1 - pi^2 / 12 (T / T_F)^2]", 50,
                           f"la cuenta exacta da $mu = {decimal(mu, 3)} thin E_F$ a $T = {decimal(HOTTEST, 1)} thin T_F$")),
        (30.1, np.inf, heat_axes()),
        (31.27, 38.02, high("C_v = pi^2 / 2 thin N k_B T / T_F = gamma T", 50,
                            "a bajas $T$, lineal: solo aportan los electrones de la franja")),
        (38.17, np.inf, level(1140, 46, RED, "a $T tilde.op T_F$ vuelve la equipartición: #h(8pt) $3/2 thin N k_B$")
         + level(1197, 32, NOTE, f"el cobre a 300 K está en $T\\/T_F = {decimal(COPPER_T, 4)}$: lejos, muy lejos")),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        return "La esfera de Fermi"
    if second < 30:
        return "Fermi-Dirac"
    return "El calor específico"


def bar_x(energy: float) -> float:
    return BARS.left + energy / 14 * (BARS.right - BARS.left)


def bar_axis() -> str:
    base = BARS.base
    marks = [rule(BARS.left, base, BARS.right, base, INK, 1.6)]
    for energy in range(0, 15, 2):
        x = bar_x(energy)
        marks.append(rule(x, base, x, base + 8, INK, 1.6))
        marks.append(level(base + 33, 27, INK, f"{energy}", x=x))
    name = "*$bold(E_F)$ (eV) #h(26pt) y #h(26pt) $bold(T_F)$*"
    marks.append(level(base + 74, 34, INK, name, x=585))
    return "".join(marks)


def bars(second: float) -> str:
    """One row per metal, each growing after the one above."""
    marks = []
    for i, (metal, density) in enumerate(DENSITIES.items()):
        grown = smooth((second - 13.35 - 0.31 * i) / 0.75)
        if not grown:
            continue
        energy = metals.fermi_energy(density)
        y, end = 1300 + 56.7 * i, bar_x(energy * grown)
        corners = [(BARS.left, y - 17), (end, y - 17), (end, y + 17), (BARS.left, y + 17)]  # fmt: skip
        marks.append(area(np.array(corners), RED if metal == "Cu" else "#B9B9B9"))
        name = level(y + 10, 32, faded(INK, grown), f"*{metal}*", x=235, align="right")
        kelvin = energy / metals.K_B / 1e4
        value = (
            f"{comma(energy, 1)} eV #h(6pt) · #h(6pt) {comma(kelvin, 1)} $times 10^4$ K"
        )
        # The longest bar has no room after it.
        inside = end > 700
        x, side, ink = (end - 14, "right", INK) if inside else (end + 12, "left", GREY)
        marks.append(name + level(y + 9, 27, faded(ink, grown), value, x, side))
    return "".join(marks)


def blur_at(energy: np.ndarray | float, f: np.ndarray | float) -> np.ndarray:
    """Page position on the chart of f(E), with E in E_F."""
    x = CHART.left + np.asarray(energy) / 2 * (CHART.right - CHART.left)
    y = CHART.base - np.asarray(f) * 402
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


def blur_axes() -> str:
    xs = [(blur_at(e, 0)[0], s) for e, s in ((0, "0"), (1, "$E_F$"), (2, "$2 E_F$"))]
    ys = [(blur_at(0, v / 5)[1], comma(v / 5, 1)) for v in range(6)]
    step = blur_at(np.array([0, 1, 1]), np.array([1, 1, 0]))
    return axes(xs, ys, "$bold(E)$", "$bold(f(E))$") + curve(
        step, "#B4B4B4", 2, "(11pt, 7pt)"
    )


def blur(second: float) -> str:
    """Occupation, filled states and the width of the layer at this temperature."""
    t = view.temperature(second)
    energy = np.linspace(0, 2, 401)
    f = fermi_gas.occupation(energy, t)
    under = blur_at(energy, 0.7 * np.sqrt(energy) * f)
    corners = np.concatenate([under, blur_at(np.array([2, 0]), 0)])
    x, y = blur_at(0.53, 0.2)
    marks = [
        area(corners, "#E9D5D1"),
        level(y + 10, 29, "#AE3F33", "$bold(g(E) thin f(E))$", x=x),
        curve(blur_at(energy, f), RED, 5),
        level(1325, 36, INK, f"$bold(T = {decimal(t, 2)} thin T_F)$", 936, "right"),
    ]
    if (grown := smooth((t - 0.004) / 0.02)) > 0:
        start, stop = blur_at(np.array([1 - 2 * t, 1 + 2 * t]), 0.5)
        blue = faded(BLUE, grown)
        marks.append(rule(*start, *stop, blue, 2.4))
        for tip, way in ((start, 1), (stop, -1)):
            head = tip + np.array([(0, 0), (11 * way, 6), (11 * way, -6)])
            marks.append(area(head, blue))
        name = level(stop[1] + 9, 30, blue, "$tilde.op 4 k_B T$", stop[0] + 14, "left")
        marks.append(name)
    return "".join(marks)


def heat_at(t: np.ndarray | float, heat: np.ndarray | float) -> np.ndarray:
    """Page position on the chart of C_v, both axes logarithmic."""
    x = 828 + 245.5 * np.log10(t)
    y = 1361 - 161.3 * np.log10(heat)
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


def heat_axes() -> str:
    left, base = CHART.left, CHART.base
    xs = [(heat_at(10.0**p, 1)[0], f"$10^({p})$") for p in range(-2, 1)]
    ys = [(heat_at(1, 10.0**p)[1], f"$10^({p})$") for p in range(-2, 1)]
    marks = [axes(xs, ys, "$bold(T\\/T_F)$", "$bold(C_v\\/N k_B)$", (62, 1507))]
    minor = [d * 10.0**p for p in range(-3, 1) for d in range(2, 10)]
    for value in minor:
        x, y = heat_at(value, value)
        if left < x < CHART.right:
            marks.append(rule(x, base, x, base + 5, INK, 1.2))
        if CHART.top < y < base:
            marks.append(rule(left - 5, y, left, y, INK, 1.2))
    return "".join(marks)


@lru_cache(maxsize=1)
def heat_curve() -> np.ndarray:
    t = np.geomspace(0.0075, 3, 160)
    return heat_at(t, np.array([fermi_gas.heat_capacity(v) for v in t]))


def heat_lines(second: float) -> str:
    """The exact curve, then its two limits, then copper."""
    marks = []
    if come := smooth((second - 31.6) / 1.5):
        points = heat_curve()
        marks.append(curve(points[: max(2, round(come * len(points)))], RED, 5))
    if come := smooth((second - 33.3) / 1.7):
        slope = np.pi**2 / 2
        first, last = 2e-3, 1.5 / slope
        end = first * (last / first) ** come
        ends = heat_at(np.array([first, end]), slope * np.array([first, end]))
        marks.append(curve(ends, BLUE, 2.4, "(11pt, 7pt)"))
        ink = faded(BLUE, smooth((second - 34.2) / 0.5))
        marks.append(formula(1597, 30, ink, "pi^2 / 2 T / T_F", x=510))
    if come := smooth((second - 38.5) / 0.4):
        y = heat_at(1, 1.5)[1]
        ink = faded(GREY, come)
        marks.append(
            curve(np.array([(CHART.left, y), (CHART.right, y)]), ink, 2, "(11pt, 7pt)")
        )
        marks.append(level(y - 15, 31, ink, "*clásico: $bold(3\\/2)$*", 190, "left"))
    if come := smooth((second - 40.15) / 0.4):
        at = heat_at(COPPER_T, np.pi**2 / 2 * COPPER_T)
        style = f'fill: rgb("{RED}"), stroke: 1.2pt + rgb("{INK}")'
        marks.append(circle(at, 10 * come, style))
        name = level(
            at[1] + 34, 30, faded(INK, come), "*Cu, 300 K*", at[0] + 16, "left"
        )
        marks.append(name)
    return "".join(marks)


def moving(second: float) -> list[tuple[float, str]]:
    """Marks that change with the frame, as (opacity, marks)."""
    sphere_end, blur_end = SCENE_ENDS
    parts = []
    if opacity := on_page(second, 12.93, sphere_end):
        parts.append((opacity, bars(second)))
    if opacity := on_page(second, 22.62, blur_end):
        parts.append((opacity, blur(second)))
    if opacity := on_page(second, 30.1, np.inf):
        parts.append((opacity, heat_lines(second)))
    camera = view.camera(second)
    grown = smooth((second - 0.1) / 0.85)
    names = "".join(
        level(y + 11, 44, "#555555", f"$bold(k_{axis})$", x=x)
        for axis, (x, y) in kspace.names(camera, view.AXIS_NAME).items()
    )
    parts.append((grown, names))
    if grown := view.vector_grown(second):
        x, y = camera.page(1.27 * view.SURFACE * view.VECTOR)
        parts.append((grown, level(y + 13, 52, BLUE, "$bold(k_F)$", x=x)))
    return parts


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        scene = view.sphere(second)
        images.append(film.compose(second, scene, title(second), cues, moving(second)))
    return images


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("fermi", reel, __doc__)

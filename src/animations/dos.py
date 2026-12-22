"""Render the density of states reel: `python -m animations.dos [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import bands_sim, film
from animations import dos_sim as sim
from animations import dos_view as view
from animations.bands_sim import ALUMINIUM, SILICON
from animations.canvas import between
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
    vertical,
)  # fmt: skip
from animations.marks import area, curve, faded, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

CHART = film.Frame()
PURPLE, BAR = "#4B2A86", "#AB4C3C"
TITLE_AT = 90, 1507
METAL = 188, 47.8, 726  # page x of E = 0, pixels per eV and per unit of g
SEMI = 682.5, 38.4, 220.5
METAL_MESH, SEMI_MESH = 14, 12  # points along each side of the plotted meshes
MASS_HEIGHT = 391.5  # pixels per electron mass
MEASURED_HEAT, MEASURED_MASSES = 1.35, (0.92, 0.19)
METAL_END, SEMI_END = SCENE_ENDS


@lru_cache(maxsize=1)
def fermi() -> float:
    return bands_sim.fermi_energy(ALUMINIUM, electrons=3)


@lru_cache(maxsize=1)
def silicon() -> tuple[float, float]:
    return bands_sim.gap(SILICON, filled=4)


@lru_cache(maxsize=1)
def masses() -> tuple[float, float]:
    return sim.masses()


def power(value: float) -> str:
    """One significant digit and its power of ten, in Typst maths."""
    digit, exponent = f"{value:.0e}".split("e")
    return f"{digit} times 10^({int(exponent)})"


@lru_cache(maxsize=1)
def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    heat = sim.heat_constant(
        sim.density(np.array([fermi()]), ALUMINIUM, sim.FINE).item()
    )
    free = sim.heat_constant(
        sim.free_density(sim.free_fermi(3, ALUMINIUM), 3, ALUMINIUM)
    )
    _, share = silicon()
    waves = len(bands_sim.plane_waves())
    return [
        (0.65, 3.42, low("g(E) = 1/V thin script(sum)_i thin delta(E - epsilon_i)", 62,
                         "¿cuántos estados hay alrededor de cada energía?")),
        (3.55, 6.12, low("g(E) = script(integral)_\"1ZB\" (d^3 k)/(2 pi)^3 delta(E - E(upright(bold(k))))", 58.5,
                         "en la práctica: #h(6pt) una malla de puntos $upright(bold(k))$ y un histograma")),
        (*CARD, level(938, 85, INK, "*La densidad de estados*")
         + level(1026, 65.7, RED, "termodinámica microscópica")),
        (10.95, METAL_END, metal_chart()),
        (11.4, 14.95, level(1143, 42.5, RED, f"$script(integral)_0^(E_F) g thin d E = 3$ electrones por átomo $#h(8pt) => #h(14pt) E_F = {decimal(fermi(), 2)}$ eV")
         + level(1200, 32, NOTE, f"casi la $sqrt(E)$ libre (punteada); #h(6pt) el rizado viene de la malla, de ${METAL_MESH}^3$ puntos")),
        (13.35, METAL_END, fermi_line()),
        (15.1, METAL_END, high("gamma = pi^2/3 thin k_B^2 thin g(E_F)", 46,
                               f"en mJ/(mol K#super[2]): #h(6pt) bandas {comma(heat, 2)} #h(6pt) · #h(6pt) libre {comma(free, 2)} #h(6pt) · #h(6pt) medido {comma(MEASURED_HEAT, 2)}")),
        (19, SEMI_END, semi_chart()),
        (19.6, 24.15, level(1137, 49, RED, f"*silicio: #h(12pt) {SEMI_MESH**3} puntos k, {waves} ondas planas*")
         + level(1197, 32, NOTE, "8 electrones por celda llenan la valencia: #h(6pt) $E_F$ cae en el gap")),
        (24.25, SEMI_END, high("N = script(integral) g(E) thin f(E) thin d E #h(84pt) n prop upright(e)^(-E_g\\/2 k_B T)", 48,
                               f"electrones en la conducción, por celda: #h(6pt) ${power(sim.carriers(300))}$ a 300 K, #h(6pt) ${power(sim.carriers(800))}$ a 800 K", y=1126, note_y=1197, note_size=29.5)),
        (30, np.inf, mass_chart()),
        (30.8, 38.15, high("v_g = 1/planck (partial E)/(partial upright(bold(k))), #h(90pt) m^* = planck^2 lr(size: #55%, ((partial^2 E)/(partial k^2)))^(-1)", 48,
                           f"en el mínimo de la conducción del Si, a {comma(share, 3)} de $Gamma$ a $X$ (medido: 0,85)", note_size=31)),
        (38.4, np.inf, level(1137, 44, RED, "$H(upright(bold(k))) => [E(upright(bold(k))), thin g(E)] => (E_F, thin v_g, thin m^*, thin sigma, thin R_H, thin U, thin C_v)$")
         + level(1200, 32, NOTE, "las bandas y la densidad de estados lo contienen todo")),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        return "Aluminio: casi libre"
    if second < 30:
        return "Silicio: el gap en la DOS"
    return "Lo que dan las bandas"


def on_chart(energy: np.ndarray, value: np.ndarray, scale: tuple) -> np.ndarray:
    zero, wide, tall = scale
    value = np.broadcast_to(value, np.shape(energy))
    return np.stack([zero + wide * energy, CHART.base - tall * value], axis=-1)


def ends(scale: tuple) -> np.ndarray:
    """The energies at the two sides of the chart."""
    return (np.array([CHART.left, CHART.right]) - scale[0]) / scale[1]


def box(x0: float, x1: float, top: float) -> np.ndarray:
    return np.array([(x0, CHART.base), (x0, top), (x1, top), (x1, CHART.base)])


def metal_chart() -> str:
    zero, wide, tall = METAL
    xs = [(zero + wide * e, comma(e, 1)) for e in np.arange(0, 15.1, 2.5)]
    ys = [(CHART.base - tall * g, comma(g, 1)) for g in np.arange(0, 0.61, 0.1)]
    energy = np.linspace(0, ends(METAL)[1], 200)
    points = on_chart(energy, sim.free_density(energy, 3, ALUMINIUM), METAL)
    marks = axes(xs, ys, "$bold(E)$ (eV)", "$bold(g(E))$ (estados/eV/átomo)", TITLE_AT)
    marks += curve(points, GREY, 2, "(12pt, 8pt)")
    return marks + level(1643, 33, GREY, "$bold(prop sqrt(E))$", 357)


def fermi_line() -> str:
    x = METAL[0] + METAL[1] * fermi()
    marks = rule(x, CHART.top, x, CHART.base, PURPLE, 3)
    return marks + level(1335, 36, PURPLE, "$bold(E_F)$", x + 12, "left")


def semi_chart() -> str:
    zero, wide, tall = SEMI
    xs = [(zero + wide * e, f"${e}$") for e in range(-10, 6, 5)]
    ys = [(CHART.base - tall * g, comma(g, 1)) for g in np.arange(0, 2.1, 0.5)]
    marks = area(box(zero, zero + wide * silicon()[0], CHART.top), "#E4E4E4")
    marks += axes(xs, ys, "$bold(E - E_v)$ (eV)", "$bold(g(E))$", TITLE_AT)
    marks += vertical((zero + wide * silicon()[0] / 2 + 5, 1492), 28, "*gap*")
    marks += level(1320, 29.5, RED, "*valencia: llena*", 203, "left")
    return marks + level(1320, 29.5, BLUE, "*conducción: vacía*", 737, "left")


def mass_chart() -> str:
    xs = [(378, ""), (737, "")]
    ys = [(CHART.base - MASS_HEIGHT * m, comma(m, 1)) for m in np.arange(0, 1.1, 0.2)]
    marks = axes(xs, ys, "", "$bold(m^*\\/m_e)$", TITLE_AT)
    for (x, _), name in zip(xs, "lt", strict=True):
        marks += level(1772, 36, INK, f"$m_{name}^*$", x)
    marks += level(1310, 29, RED, "*calculado*", 935, "right")
    return marks + level(1349, 29, INK, "*medido*", 935, "right")


@lru_cache
def swept_curve(crystal: bands_sim.Crystal) -> tuple[np.ndarray, np.ndarray]:
    scale, mesh = (METAL, METAL_MESH) if crystal == ALUMINIUM else (SEMI, SEMI_MESH)
    energy = np.linspace(*ends(scale), 600)
    return energy, sim.density(energy, crystal, mesh)


def stretch(
    crystal: bands_sim.Crystal, scale: tuple, start: float, stop: float
) -> np.ndarray:
    """The curve on the page between two energies."""
    energy, value = swept_curve(crystal)
    inside = energy[(energy > start) & (energy < stop)]
    along = np.concatenate([[start], inside, [stop]])
    return on_chart(along, np.interp(along, energy, value), scale)


def filled(points: np.ndarray, opacity: float) -> str:
    feet = [(points[-1, 0], CHART.base), (points[0, 0], CHART.base)]
    return area(np.concatenate([points, feet]), faded(RED, opacity))


def metal_curve(second: float) -> str:
    first, last = ends(METAL)
    front = first + between(second, 11.3, 13.33) * (last - first)
    if front - first < 0.02:
        return ""
    under = stretch(ALUMINIUM, METAL, first, min(front, fermi()))
    line = stretch(ALUMINIUM, METAL, first, front)
    return filled(under, 0.25) + curve(line, RED, 4)


def semi_curves(second: float) -> str:
    """Valence up to the middle of the gap, conduction from there on."""
    first, last = ends(SEMI)
    middle = silicon()[0] / 2
    front = first + between(second, 19.67, 21.97) * (last - first)
    if front - first < 0.02:
        return ""
    valence = stretch(SILICON, SEMI, first, min(front, middle))
    marks = filled(valence, 0.31) + curve(valence, RED, 4)
    if front > middle + 0.02:
        marks += curve(stretch(SILICON, SEMI, middle, front), BLUE, 4)
    return marks


def bars(second: float) -> str:
    marks = ""
    for left, start, ours, measured in zip(
        (261, 619), (31, 31.67), masses(), MEASURED_MASSES, strict=True
    ):
        grown = between(second, start, start + 1)
        told = between(second, start + 0.15, start + 0.85)
        if not grown:
            continue
        top = CHART.base - MASS_HEIGHT * grown * ours
        marks += area(box(left, left + 115, top), BAR)
        marks += level(top - 14, 29, faded(RED, told), comma(ours, 2), left + 57)
        top = CHART.base - MASS_HEIGHT * grown * measured
        marks += curve(box(left + 122, left + 237, top), INK, 2.5)
        marks += level(top - 14, 29, faded(INK, told), comma(measured, 2), left + 179)
    return marks


def moving(second: float) -> list[tuple[float, str]]:
    """The marks that change with the frame, as (opacity, marks)."""
    if second < METAL_END:
        return [(on_page(second, 11, METAL_END), metal_curve(second))]
    if second < SEMI_END:
        return [(on_page(second, 19, SEMI_END), semi_curves(second))]
    return [(1, bars(second))]


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [
        film.compose(
            second, view.picture(second), title(second), words(), moving(second)
        )
        for second in (frame / FPS for frame in frames)
    ]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    words()  # The workers inherit its numbers instead of solving the bands again.
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("dos", reel, __doc__)

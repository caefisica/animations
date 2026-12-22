"""Render the band theory reel: `python -m animations.bands [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import bands_sim, film
from animations import bands_view as view
from animations.film import (
    BLUE,
    CARD,
    INK,
    NOTE,
    RED,
    SCENE_ENDS,
    axes,
    decimal,
    low,
    on_page,
)  # fmt: skip
from animations.marks import area, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

CHART = film.Frame()
PURPLE, FILLED = "#4B2A86", "#AE5545"
METAL_RANGE, SILICON_RANGE = (0, 20), (-13, 9)  # eV
COUNT = {"SILICON": 8, "ALUMINIUM": 10, "EMPTY": 10}  # bands drawn
MEASURED = 1.12  # gap of silicon at 300 K, eV
THERMAL = 8.617333e-5 * 300  # eV

# Name, note, gap in eV, left edge on the page, and when it comes.
SOLIDS = (
    ("metal", "Al: #h(6pt) sin gap", 0, 156, 31.15),
    ("semiconductor", f"Si: #h(6pt) {comma(MEASURED, 2)} eV", MEASURED, 463, 32.35),
    ("aislante", "diamante 5,5 eV #h(6pt) · #h(6pt) NaCl 8,5 eV", 5.5, 771, 33.8),
)
EV = 29.5  # page pixels per eV in the bars


@lru_cache(maxsize=1)
def metal_fermi() -> float:
    return bands_sim.fermi_energy(bands_sim.ALUMINIUM, electrons=3)


@lru_cache(maxsize=1)
def silicon_gap() -> tuple[float, float]:
    return bands_sim.gap(bands_sim.SILICON, filled=4)


@lru_cache(maxsize=3)
def energies(crystal: str) -> np.ndarray:
    """Along the path: metals from the bottom band, silicon from the valence top."""
    solid = getattr(bands_sim, crystal)
    found = bands_sim.bands(view.WAVES, solid, COUNT[crystal])
    at_gamma = bands_sim.bands(np.zeros((1, 3)), solid, COUNT[crystal])[0]
    return found - at_gamma[3 if crystal == "SILICON" else 0]


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    metal_end, silicon_end = SCENE_ENDS
    fermi, (gap, _) = metal_fermi(), silicon_gap()
    first, second, third = bands_sim.SILICON.form.values()
    waves = len(bands_sim.plane_waves())
    return [
        (0.62, 3.45, level(1637, 55, RED, "$E_n (upright(bold(k)))$ #h(8pt) vive en la zona de Brillouin")
         + level(1703, 32, NOTE, "se dibuja a lo largo de un camino entre puntos de alta simetría")),
        (3.6, 6.1, low("L -> Gamma -> X -> W -> K -> Gamma", 62,
                       "la zona de la fcc: #h(6pt) Al, Cu, Si, diamante, NaCl", 1617, 1703)),
        (*CARD, level(942, 98, INK, "*La teoría de bandas*")
         + level(1026, 65.7, RED, "ejemplos: #h(10pt) Al y Si")),
        (8.25, 9.97, low("H_(G G') = |upright(bold(k)) + upright(bold(G))|^2 thin delta_(G G') + V(|upright(bold(G)) - upright(bold(G))'|) thin S(upright(bold(G)) - upright(bold(G))')", 45,
                         "pseudopotencial empírico: #h(6pt) la ecuación central, en 3D", 1617, 1703)),
        (10.95, metal_end, chart(METAL_RANGE, range(0, 21, 5)) + empty_lattice()),
        (11.4, 15.02, level(1137, 46, INK, "*aluminio: #h(8pt) casi electrones libres*")
         + level(1197, 32, NOTE, "punteada, la red vacía ($V = 0$): #h(6pt) el potencial solo abre gaps pequeños")),
        (15.1, metal_end, level(1137, 48, RED, f"$E_F = {decimal(fermi, 2)}$ eV #h(8pt) corta las bandas")
         + level(1197, 32, NOTE, "justo encima de los estados llenos hay estados vacíos: #h(6pt) conduce")),
        (15.2, metal_end, fermi_line(fermi)),
        (19, silicon_end, gap_band(gap) + chart(SILICON_RANGE, range(-10, 6, 5))),
        (19.72, 24.1, level(1137, 44, INK, "*Cohen y Bergstresser (1966): #h(8pt) tres números*")
         + level(1197, 30, NOTE, f"$V(sqrt(3)) = {decimal(first, 2)}, #h(8pt) V(sqrt(8)) = {decimal(second, 2)}, "
                 f"#h(8pt) V(sqrt(11)) = {decimal(third, 2)}$ Ry; #h(6pt) {waves} ondas planas")),
        (24.2, silicon_end, level(1137, 48, RED, f"gap indirecto: #h(8pt) $E_g = {decimal(gap, 2)}$ eV #h(8pt) (medido: {comma(MEASURED, 2)})")
         + level(1197, 32, NOTE, "la valencia culmina en $Gamma$; #h(6pt) la conducción tiene su mínimo cerca de $X$")),
        (30.55, np.inf, level(1137, 48.5, RED, "*dónde cae $bold(E_F)$, y cuánto vale el gap*")
         + level(1197, 32, NOTE, f"frente a la energía térmica: #h(6pt) $k_B T = {decimal(THERMAL, 3)}$ eV a 300 K")),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        return "Aluminio: un metal"
    if second < 30:
        return "Silicio: un semiconductor"
    return "Metal, semiconductor, aislante"


def chart_x(walked: np.ndarray | float) -> np.ndarray | float:
    return CHART.left + walked / view.STOPS[-1] * (CHART.right - CHART.left)


def chart_y(
    energy: np.ndarray | float, limits: tuple[float, float]
) -> np.ndarray | float:
    low_end, high_end = limits
    return CHART.base - (energy - low_end) / (high_end - low_end) * (
        CHART.base - CHART.top
    )


def chart(limits: tuple[float, float], ticks: range) -> str:
    xs = [
        (chart_x(stop), f"${'Gamma' if name == 'Γ' else name}$")
        for name, stop in zip(bands_sim.PATH, view.STOPS, strict=True)
    ]
    ys = [(chart_y(tick, limits), f"${tick}$") for tick in ticks]
    guides = [rule(x, CHART.top, x, CHART.base, "#CBCBCB", 1.5) for x, _ in xs[1:-1]]
    return "".join(guides) + axes(xs, ys, "", "$bold(E)$ (eV)", (98, 1507))


def lines(
    walked: np.ndarray, energy: np.ndarray, limits: tuple[float, float], style: tuple
) -> str:
    """One band, cut where it leaves the chart."""
    fine = np.linspace(walked[0], walked[-1], 4 * len(walked))
    y = np.interp(fine, walked, energy)
    inside = np.flatnonzero((y >= limits[0]) & (y <= limits[1]))
    runs = np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1)
    return "".join(
        curve(np.column_stack([chart_x(fine[run]), chart_y(y[run], limits)]), *style)
        for run in runs
        if len(run) > 1
    )


def empty_lattice() -> str:
    style = "#B4B4B4", 2, "(9pt, 6pt)"
    bands = np.unique(energies("EMPTY").round(6), axis=1)
    return "".join(lines(view.WALKED, band, METAL_RANGE, style) for band in bands.T)


def fermi_line(fermi: float) -> str:
    y = chart_y(fermi, METAL_RANGE)
    name = level(y - 12, 34, PURPLE, "$bold(E_F)$", 948, "right")
    return rule(CHART.left, y, CHART.right, y, PURPLE, 3) + name


def gap_band(gap: float) -> str:
    x0, x1 = CHART.left, CHART.right
    y0, y1 = chart_y(gap, SILICON_RANGE), chart_y(0, SILICON_RANGE)
    return area(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), "#E0E0E0")


def swept_bands(crystal: str, limits: tuple[float, float], walked: float) -> str:
    """The bands from the start of the path to where the marker is."""
    count = np.searchsorted(view.WALKED, walked)
    if not count:
        return ""
    along = np.append(view.WALKED[:count], walked)
    marks = []
    for index, band in enumerate(energies(crystal).T):
        colour = BLUE if crystal == "SILICON" and index > 3 else RED
        reached = np.append(band[:count], np.interp(walked, view.WALKED, band))
        marks.append(lines(along, reached, limits, (colour, 4)))
    return "".join(marks)


def band_names() -> str:
    """Set over the bands, on a paper halo so that the lines do not cross them."""
    marks = []
    for y, colour, name in (
        (1301, BLUE, "conducción (vacía)"),
        (1711, RED, "valencia (llena)"),
    ):
        text = f"*{name}*"
        halo = f'#text(stroke: 9pt + rgb("#FDFDFD"))[{text}]'
        marks.append(level(y, 29, colour, halo, 176, "left"))
        marks.append(level(y, 29, colour, text, 176, "left"))
    return "".join(marks)


def indirect(second: float) -> str:
    """The jump from the valence top to the conduction bottom."""
    if not (grown := smooth((second - 24.4) / 0.5)):
        return ""
    gap, share = silicon_gap()
    at = view.STOPS[1] + share * (view.STOPS[2] - view.STOPS[1])
    start = np.array([chart_x(view.STOPS[1]), chart_y(0, SILICON_RANGE)])
    stop = np.array([chart_x(at), chart_y(gap, SILICON_RANGE)])
    tip = start + grown * (stop - start)
    way = (stop - start) / np.linalg.norm(stop - start)
    side = np.array([-way[1], way[0]])
    neck = tip - 13 * way
    ink = faded(INK, grown)
    name = level(1490, 33, ink, f"*$bold(E_g = {decimal(gap, 2)})$ eV*", 594, "left")
    head = area(np.array([tip, neck + 5 * side, neck - 5 * side]), ink)
    return rule(*start, *neck, ink, 2.6) + head + name


def solid(name: str, note: str, gap: float, left: float) -> str:
    """Filled states, the gap, and the empty states above it."""
    right, top, base = left + 154, 1300, 1670
    filled_top = 1527 if gap else 1468
    empty_base = filled_top - gap * EV
    fermi = filled_top - gap * EV / 2
    middle = (left + right) / 2

    def box(y0: float, y1: float, fill: str, edge: str) -> str:
        corners = np.array(
            [(left, y0), (right, y0), (right, y1), (left, y1), (left, y0)]
        )
        return (area(corners, fill) if fill else "") + curve(corners, edge, 2.2)

    return (
        box(filled_top, base, FILLED, "#3A2A2A")
        + box(top, empty_base, "", BLUE)
        + curve(
            np.array([(left - 31, fermi), (right + 30, fermi)]),
            PURPLE,
            2.8,
            "(17pt, 8pt)",
        )
        + level(fermi + 8, 30, PURPLE, "$bold(E_F)$", right + 38, "left")
        + level(1255, 37, INK, f"*{name}*", middle)
        + level(1737, 28, NOTE, note, middle)
    )


def moving(second: float) -> list[tuple[float, str]]:
    """Marks that change with the frame, as (opacity, marks)."""
    metal_end, silicon_end = SCENE_ENDS
    parts = []
    walked = view.swept(second)
    if opacity := on_page(second, 11.3, metal_end):
        reach = view.STOPS[-1] if walked is None else walked
        parts.append((opacity, swept_bands("ALUMINIUM", METAL_RANGE, reach)))
    if opacity := on_page(second, 19, silicon_end):
        reach = walked or (view.STOPS[-1] if second > 21 else 0)
        marks = swept_bands("SILICON", SILICON_RANGE, reach) + band_names()
        parts.append((opacity, marks + indirect(second)))
    for name, note, gap, left, start in SOLIDS:
        if opacity := smooth((second - start) / 0.8):
            parts.append((opacity, solid(name, note, gap, left)))
    labels = "".join(
        level(
            y + 15,
            46,
            faded("#111111", grown),
            f"$bold({'Gamma' if name == 'Γ' else name})$",
            x=x,
        )
        for name, (x, y), grown in view.names(second)
        if grown
    )
    parts.append((1, labels))
    return parts


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        scene = view.zone(second)
        images.append(film.compose(second, scene, title(second), cues, moving(second)))
    return images


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("bands", reel, __doc__)

"""Render the silicon bands reel: `python -m animations.silicon [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import bands_sim, canvas, film, typeset
from animations import silicon_sim as sim
from animations.bands_sim import SILICON
from animations.canvas import between
from animations.film import BLUE, INK, RED, axes, clipped, decimal
from animations.marks import area, circle, curve, faded, rule
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import paint_all

SECONDS = 30
SHOTS = Path("media/silicon-shots")
COOL = 2.5  # blue added to the crystal, of 255
NOTE, GUIDE = "#606060", "#CBCBCB"

# Page boxes, as (left, top, side).
WHOLE, SMALL = (0, 270, 1080), (195, 165, 690)
CHART = film.Frame(left=187.5, right=997.5, top=225, base=1035)
DEEP, HIGH = -110, 8  # eV, ends of the potential chart
FAR = 3.0  # Å
PULL = 4 * 14.39964  # Z e², eV Å
CORE = 0.8  # Å
FLOOR, CEILING = -13, 6  # eV, ends of the band chart
BANDS = 10  # enough to reach the top of the chart
MEASURED = 1.12  # gap at 300 K, eV
CUT = (274.5, 900, 805.5, 1275)  # left, top, right, bottom
NUCLEI = ((1 / 8, 1 / 8), (5 / 8, 1 / 8), (3 / 8, 7 / 8), (7 / 8, 7 / 8))

# Density over its mean, from white to dark red.
TONES = (
    (0.0, 255, 255, 255), (0.2, 252, 245, 243), (0.6, 247, 224, 215),
    (1.0, 243, 204, 189), (1.2, 240, 193, 175), (1.6, 231, 159, 133),
    (2.0, 221, 122, 89), (2.2, 216, 106, 70), (2.4, 206, 93, 57),
    (2.8, 179, 72, 41), (3.0, 166, 60, 33), (3.4, 147, 44, 21),
)  # fmt: skip


@lru_cache(maxsize=1)
def gap() -> tuple[float, float]:
    return bands_sim.gap(SILICON, filled=sim.FILLED)


@lru_cache(maxsize=1)
def energies() -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Distance walked, energies from the valence top, and where the points fall."""
    waves, walked, stops = sim.band_path()
    top = bands_sim.bands(np.zeros((1, 3)), SILICON, sim.FILLED).max()
    return walked, bands_sim.bands(waves, SILICON, BANDS) - top, stops


@lru_cache(maxsize=1)
def words() -> list[tuple[float, float, float, float, str]]:
    """Everything still: the frames it comes and goes between, and its marks."""
    first, second, third = SILICON.form.values()
    count = len(bands_sim.plane_waves())
    wide, share = gap()
    return [
        (10, 30, 112, 120, level(1460, 71, INK, "*Las bandas del silicio*")),
        (9, 36, 112, 120, level(1518, 42.2, RED, "con un pseudopotencial empírico")),
        (32, 60, 112, 120, level(1582, 30.4, NOTE, "Cohen y Bergstresser, Phys. Rev. 141, 789 (1966)")),
        (49, 76, 112, 120, level(1657, 30, NOTE, "celda del cristal y carga de valencia calculada (en rojo)")),

        (122, 134, 292, 300, level(82, 52.9, INK, "El pseudopotencial")),
        (127, 142, 292, 300, level(150, 30.5, NOTE, "potencial que siente un electrón de valencia cerca de un átomo de Si ($Z = 4$)")),
        (121, 128, 292, 300, potential_chart()),
        (141, 157, 292, 300, level(896, 35.5, NOTE, "$-Z e^2\\/r$", 261)),
        (190, 215, 292, 300, level(417, 33.8, RED, f"coraza vacía ($r_c = {decimal(CORE, 1)}$ Å)", 654)),
        (186, 215, 292, 300, formula(1174, 48.7, RED, "V(r) = 0 #h(30pt) \"si\" r < r_c, #h(100pt) V(r) = -(Z e^2)/r #h(28pt) \"si\" r > r_c")),
        (220, 244, 292, 300, level(1267, 35, INK, "los 10 electrones internos ya ocupan los estados del pozo profundo:")),
        (229, 258, 292, 300, level(1309, 35.4, INK, "los 4 de valencia no pueden estar ahí y sienten un potencial débil")),
        (199, 223, 292, 300, level(1375, 28.4, NOTE, "discontinua: $-Z e^2\\/r$, núcleo sin electrones internos #h(18pt) $r_c$: radio de coraza")),
        (260, 291, 292, 300, level(1425, 29.5, NOTE, "modelo de Ashcroft: ilustra la idea; las bandas usan el de Cohen y Bergstresser")),

        (300, 314, 472, 490, level(82, 52.9, INK, "La ecuación en ondas planas")),
        (315, 326, 472, 480, formula(945, 46, RED, "psi_upright(bold(k)) (upright(bold(r))) = attach(script(sum), br: upright(bold(G))) c_upright(bold(G)) thin e^(upright(i) (upright(bold(k)) + upright(bold(G))) dot upright(bold(r)))")),
        (332, 352, 472, 480, formula(1050, 36.4, RED, "H_(upright(bold(G)) upright(bold(G))') = underbrace(inline(planck^2/(2 m)) |upright(bold(k)) + upright(bold(G))|^2 delta_(upright(bold(G)) upright(bold(G))'), \"cinética\") + underbrace(V(|upright(bold(G)) - upright(bold(G))'|) cos[(upright(bold(G)) - upright(bold(G))') dot bold(tau)], \"pseudopotencial\")")),
        (344, 358, 472, 480, formula(1140, 40, RED, "attach(script(sum), br: upright(bold(G))') H_(upright(bold(G)) upright(bold(G))') thin c_(upright(bold(G))') = E thin c_upright(bold(G))")),
        (348, 366, 472, 480, level(1212, 30.5, NOTE, "*G*: vectores de la red recíproca #h(24pt) $bold(tau)$: posición de los dos átomos de la base")),
        (373, 402, 472, 480, level(1267, 35.6, INK, "solo tres valores de $V$ son distintos de cero:")
         + level(1323, 37.2, INK, f"$V\\(sqrt(3)\\) = {decimal(first, 2)} #h(78pt) V\\(sqrt(8)\\) = +{decimal(second, 2)} #h(78pt) V\\(sqrt(11)\\) = +{decimal(third, 2)}$ #h(32pt) Ry")),
        (396, 416, 472, 480, level(1381, 30.9, NOTE, f"$|upright(bold(G))|$ en unidades de $2 pi\\/a$, #h(6pt) $a = {decimal(SILICON.side, 2)}$ Å; #h(6pt) 1 Ry = {comma(bands_sim.RYDBERG, 1)} eV")),
        (415, 430, 472, 480, level(1440, 30.1, NOTE, f"una matriz de {count} ondas planas por cada *k*: se diagonaliza y salen las bandas")),

        (486, 498, 682, 690, level(82, 52.9, INK, "Bandas de energía")),
        (486, 510, 682, 690, level(151, 31.4, NOTE, "energía de cada estado electrónico frente a su vector de onda *k*")),
        (493, 514, 682, 690, level(188, 31.9, NOTE, "azul: bandas de valencia (llenas) #h(24pt) rojo: bandas de conducción (vacías)")),
        (590, 602, 682, 690, gap_band()),
        (482, 490, 682, 690, band_chart()),
        (490, 508, 682, 690, level(1425, 28.4, NOTE, "$Gamma, X, L, K$: puntos de simetría de la zona de Brillouin; #h(4pt) cero en el máximo de valencia")),
        (586, 604, 682, 690, level(1185, 55.7, RED, f"banda prohibida: $E_g = {decimal(wide, 2)}$ eV")),
        (603, 627, 682, 690, level(1248, 35.9, NOTE, f"experimental: {comma(MEASURED, 2)} eV #h(24pt) (este modelo da el {100 * wide / MEASURED:.0f} %)")),
        (626, 653, 682, 690, level(1320, 33.9, INK, "indirecta: el máximo de valencia está en $Gamma$; el mínimo de conducción,")
         + level(1361, 35.9, INK, f"a {comma(share, 2)} de la distancia de $Gamma$ a $X$ (experimental: 0,85)")),
        (658, 680, 682, 690, level(1470, 31, NOTE, "un pseudopotencial local subestima el gap; corregirlo pide términos no locales")),

        (698, 718, 883, 899, level(82, 52.9, INK, "La carga de los enlaces")),
        (715, 733, 883, 899, level(1305, 28.6, NOTE, "corte por el plano (110): gris, núcleos; rojo, densidad electrónica")),
        (769, 790, 883, 899, level(1374, 35.6, INK, "los 4 electrones de valencia de cada átomo")),
        (779, 800, 883, 899, level(1415, 35.6, INK, "se acumulan a mitad de camino entre vecinos: el enlace covalente")),
        (811, 833, 883, 899, level(1477, 26, NOTE, f"superficie 3D: densidad = {comma(sim.SURFACE, 1)} veces la media #h(20pt) (máximo: {comma(sim.charge().max(), 1)} veces, en el centro del enlace)")),
        (832, 854, 883, 899, level(1522, 29.2, NOTE, f"{sim.FILLED} bandas ocupadas, ${sim.MESH} times {sim.MESH} times {sim.MESH}$ vectores *k* #h(20pt) (Walter y Cohen, 1971)")),
    ]  # fmt: skip


def across(share: np.ndarray | float) -> np.ndarray | float:
    return CHART.left + share * (CHART.right - CHART.left)


def up(energy: np.ndarray | float, lowest: float, highest: float) -> np.ndarray | float:
    share = (energy - lowest) / (highest - lowest)
    return CHART.base - share * (CHART.base - CHART.top)


def slab(x0: float, y0: float, x1: float, y1: float, color: str) -> str:
    return area(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), color)


def potential_chart() -> str:
    xs = [(across(r / FAR), comma(r, 1)) for r in np.arange(0, FAR + 0.1, 0.5)]
    ys = [(up(tick, DEEP, HIGH), f"${tick}$") for tick in range(-100, 1, 20)]
    edge, zero = across(CORE / FAR), up(0, DEEP, HIGH)
    return (
        slab(CHART.left, CHART.top, edge, CHART.base, "#F1F1F1")
        + level(258, 31.8, NOTE, "coraza", (CHART.left + edge) / 2)
        + rule(CHART.left, zero, CHART.right, zero, GUIDE, 1.5)
        + axes(xs, ys, "distancia al núcleo $bold(r)$ (Å)", "energía potencial (eV)",
               (70, 630), CHART, 33, 33, 38)
    )  # fmt: skip


def attraction(start: float, stop: float) -> np.ndarray:
    """Page points of the bare attraction between two distances."""
    r = np.linspace(start, stop, 200)
    return np.column_stack([across(r / FAR), up(-PULL / r, DEEP, HIGH)])


def bare_ion(frame: float) -> str:
    """The attraction with nothing in its way, up to where the drawing has arrived."""
    nearest = -PULL / DEEP
    reached = nearest + (FAR - nearest) * between(frame, 139, 165)
    if reached == nearest:
        return ""
    return curve(attraction(nearest, reached), "#8A8A8A", 3, "(11pt, 7pt)")


def felt(frame: float) -> str:
    """The potential of the empty core, up to where the drawing has arrived."""
    flat = CORE / FAR * between(frame, 146, 200)
    reached = FAR * max(flat, between(frame, 182, 220))
    if reached < 0.01:
        return ""
    zero = up(0, DEEP, HIGH)
    points = np.array([(CHART.left, zero), (across(min(reached, CORE) / FAR), zero)])
    if reached > CORE:
        points = np.concatenate([points, attraction(CORE, reached)])
    return curve(points, RED, 5)


def visitor(frame: float) -> str:
    """A valence electron that comes in as far as the core."""
    if not (seen := between(frame, 240, 252)):
        return ""
    r = FAR + (CORE - FAR) * between(frame, 244, 300)
    at = across(r / FAR), up(-PULL / r, DEEP, HIGH)
    return circle(at, 10, f'fill: rgb("{faded(RED, seen)}")')


def band_chart() -> str:
    _, _, stops = energies()
    names = ("$L$", "$Gamma$", "$X$", "$U, K$", "$Gamma$")
    xs = [
        (across(stop / stops[-1]), name)
        for stop, name in zip(stops, names, strict=True)
    ]
    ys = [(up(e, FLOOR, CEILING), comma(e, 1)) for e in np.arange(-12.5, 5.1, 2.5)]
    guides = [rule(x, CHART.top, x, CHART.base, GUIDE, 1.5) for x, _ in xs[1:-1]]
    return "".join(guides) + axes(
        xs, ys, "", "energía (eV)", (70, 630), CHART, 36, 33, 38
    )


def gap_band() -> str:
    top, bottom = up(gap()[0], FLOOR, CEILING), up(0, FLOOR, CEILING)
    return slab(CHART.left, top, CHART.right, bottom, "#F6E3E2")


def swept_bands(frame: float) -> str:
    walked, found, stops = energies()
    reached = stops[-1] * between(frame, 493, 585)
    count = np.searchsorted(walked, reached)
    if not count:
        return ""
    along = across(np.append(walked[:count], reached) / stops[-1])
    marks = ""
    for index, band in enumerate(found.T):
        energy = np.append(band[:count], np.interp(reached, walked, band))
        points = np.column_stack([along, up(energy, FLOOR, CEILING)])
        marks += clipped(points, CHART, BLUE if index < sim.FILLED else RED, 4)
    return marks


def descent(frame: float) -> str:
    """A state that slides from the conduction band at Γ to its minimum."""
    if not (seen := between(frame, 598, 610)):
        return ""
    walked, found, stops = energies()
    way = gap()[1] * between(frame, 600, 686)
    at = stops[1] + way * (stops[2] - stops[1])
    lowest = np.interp(at, walked, found[:, sim.FILLED])
    ends = [
        (across(stops[1] / stops[-1]), up(0, FLOOR, CEILING), BLUE),
        (across(at / stops[-1]), up(lowest, FLOOR, CEILING), RED),
    ]
    return "".join(
        circle((x, y), 10, f'fill: rgb("{faded(color, seen)}")') for x, y, color in ends
    )


@lru_cache(maxsize=1)
def cut_picture() -> np.ndarray:
    """The density on the (110) plane in the colours of the page."""
    left, top, right, bottom = CUT
    size = round(right - left), round(bottom - top)
    plane = Image.fromarray(sim.cut()[::-1].astype(np.float32))
    density = np.asarray(plane.resize(size, Image.Resampling.BICUBIC))
    level_at, *colours = np.array(TONES, float).T
    return np.stack([np.interp(density, level_at, tone) for tone in colours], axis=-1)


@lru_cache(maxsize=1)
def nuclei() -> str:
    left, top, right, bottom = CUT
    return "".join(
        circle(
            (left + s * (right - left), bottom - z * (bottom - top)),
            7.5,
            'fill: rgb("#888888"), stroke: 2pt + white',
        )
        for s, z in NUCLEI
    )


def blend(page: np.ndarray, picture: np.ndarray, x: int, y: int, share: float) -> None:
    under = page[y : y + len(picture), x : x + picture.shape[1]]
    under += share * (picture - under)


def place_crystal(page: np.ndarray, frame: int) -> None:
    if frame < 130:
        opacity, (x, y, side) = 1 - between(frame, 111, 121), WHOLE
    elif frame < 600:
        opacity = between(frame, 300, 309) - between(frame, 472, 482)
        x, y, side = SMALL
    else:
        opacity = between(frame, 690, 699) - between(frame, 880, 899)
        shrunk = between(frame, 690, 714)
        x, y, side = (round(a + shrunk * (b - a)) for a, b in zip(WHOLE, SMALL))
    if opacity <= 0:
        return
    with Image.open(SHOTS / f"{frame:04d}.png") as shot:
        if shot.width < side:
            raise ValueError(f"frame {frame}: the crystal is {shot.width} wide")
        shot = shot.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
        picture = np.array(shot, float)
    picture[..., 2] = np.minimum(picture[..., 2] + COOL, 255)
    blend(page, picture, x, y, opacity)


def moving(frame: int) -> list[tuple[float, str]]:
    """The marks that change with the frame, as (opacity, marks)."""
    if frame < 300:
        return [
            (
                1 - between(frame, 292, 300),
                bare_ion(frame) + felt(frame) + visitor(frame),
            )
        ]
    if 482 < frame < 690:
        return [(1 - between(frame, 682, 690), swept_bands(frame) + descent(frame))]
    return []


def painted(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    place_crystal(page, frame)
    if opacity := between(frame, 715, 734) - between(frame, 883, 899):
        blend(page, cut_picture(), round(CUT[0]), round(CUT[1]), opacity)
        typeset.stamp(page, film.still(nuclei()), opacity)
    for start, seen, leaving, gone, marks in words():
        opacity = between(frame, start, seen) - between(frame, leaving, gone)
        if opacity > 0:
            typeset.stamp(page, film.still(marks), opacity)
    for opacity, marks in moving(frame):
        if opacity > 0 and marks:
            typeset.stamp(page, typeset.layer(marks), opacity)
    return np.rint(page).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    # The workers inherit the numbers instead of solving the bands again.
    words()
    cut_picture()
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("silicon", reel, __doc__, SECONDS)

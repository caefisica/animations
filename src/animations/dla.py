"""Render the diffusion-limited aggregation reel: `python -m animations.dla [--out DIR]`.

It reads `media/dla.npz`, computed on the first run, and the frames that
`mise run dla-shots` leaves in `media/dla-shots`.
"""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, dla_sim, film, typeset
from animations.film import BLUE, GREY, INK, NOTE, RED, axes, decimal, still
from animations.marks import circle, curve, faded, rule, shown, smooth
from animations.typeset import formula, level
from animations.video import FPS, paint_all

RUNS, SHOTS = Path("media/dla.npz"), Path("media/dla-shots")
SECONDS = 34
RAMP = 0.33
PICTURE = 270  # top of the square picture
CUT = 122  # frame of the cut to the view from above
LAST = SECONDS * FPS - 1

DARK, MIDDLE, PALE = (58, 24, 14), (150, 76, 36), (224, 164, 120)
STUCK = 440  # frame at which the walker touches the aggregate

CHART = film.Frame(left=194, right=930, top=1074, base=1462)
FIT = 4, 103  # radii, in lattice sites
LIFE_FIT = 4, 80
LIFE_SHOWN = {0: 1, 5: 0, 20: 5, 40: 4}  # which of the eight runs is on the page
LIFE_AT = {0: (322.5, 313.5), 5: (757.5, 313.5), 20: (322.5, 758.5), 40: (757.5, 758.5)}
LIFE_FROM = {0: 760, 5: 772, 20: 796, 40: 808}
LIFE_GROWN = 998
DASH = 'stroke: (paint: rgb("#8A8A8A"), thickness: 1.6pt, dash: (6pt, 4pt))'


@lru_cache(maxsize=1)
def runs() -> dict[str, np.ndarray]:
    return dla_sim.load(RUNS)


def grouped(number: int) -> str:
    """Thousands apart by a thin space, from 1 000 on."""
    return f"{number:,}".replace(",", "#sym.space.thin;")


def aggregate(sites: np.ndarray, total: int, size: int, gap: bool) -> np.ndarray:
    """A square layer of `size` pixels centred on the seed, dark to pale by arrival.

    It spans whole lattice sites, so a pixel edge meets a site edge at any size.
    """
    reach = {808: 50, 648: 202, 375: 200}[size]
    side = 2 * reach + 1
    age = np.arange(len(sites)) / total
    tones = np.array([DARK, MIDDLE, PALE])
    color = np.stack([np.interp(age, (0, 0.45, 1), c) for c in tones.T], axis=-1)
    grid = np.zeros((side, side, 4), np.uint8)
    x, y = sites.T
    grid[reach - y, reach + x] = np.column_stack([color, np.full(len(sites), 255)])
    fine = grid.repeat(8, axis=0).repeat(8, axis=1)
    if gap:
        edge = np.arange(8 * side) % 8 >= 7
        fine[edge] = 0
        fine[:, edge] = 0
    image = Image.fromarray(fine, "RGBA")
    return np.asarray(image.resize((size, size), Image.Resampling.BOX))


walked = lru_cache(maxsize=1)(
    lambda: aggregate(runs()["walk_sites"], len(runs()["walk_sites"]), 808, True)
)
whole = lru_cache(maxsize=1)(
    lambda: aggregate(runs()["sites"], len(runs()["sites"]), 648, False)
)


def paste(
    page: np.ndarray, layer: np.ndarray, at: tuple[float, float], opacity: float
) -> None:
    height, width = layer.shape[:2]
    left, top = round(at[0] - width / 2), round(at[1] - height / 2)
    typeset.stamp(page[top : top + height, left : left + width], layer, opacity)


def cues() -> list[tuple[int, int, str]]:
    """Everything still, as (first frame, last frame, marks)."""
    data = runs()
    slope, _ = dla_sim.dimension(data["sites"], *FIT)
    walk, life = (270, 503), (752, LAST)
    fractal = 506, 751
    return [
        (13, 118, level(1454, 53, INK, "Cobre electrodepositado")),
        (30, 118, level(1514, 40, RED, "12#sym.space.thin;000 partículas, una a una")),
        (124, 271, level(1454, 53, INK, "*Agregación limitada por difusión*")),
        (134, 271, level(1520, 40, RED, "un fractal que crece a partir del azar")),
        (160, 271, level(1582, 30, GREY, "Witten y Sander, Phys. Rev. Lett. 47, 1400 (1981)")),
        (walk[0], walk[1], level(82, 53, INK, "Paseo aleatorio y adhesión")
         + level(157, 32, GREY, "círculo de lanzamiento")
         + circle(np.array([540, 540]), 368, DASH)),
        (308, walk[1], formula(1054, 58, RED, "chevron.l r^2 chevron.r = 4 thin D thin t")),
        (316, walk[1], level(1128, 26, NOTE, "desplazamiento cuadrático medio de un paseo aleatorio en 2D ($D$: coeficiente de difusión)")),
        (324, walk[1], level(1270, 39, INK, "1. la partícula parte del círculo de lanzamiento")),
        (354, walk[1], level(1320, 39, INK, "2. da pasos al azar por una red cuadrada")),
        (442, walk[1], level(1370, 39, INK, "3. al tocar el agregado queda adherida")),
        (459, walk[1], level(1480, 34, GREY, "se repite con la siguiente partícula, una por una")),
        (fractal[0], fractal[1], level(82, 53, INK, "Dimensión fractal")),
        (550, fractal[1], formula(932, 58, RED, "N(r) prop r^(d_f)")),
        (556, fractal[1], level(1002, 32, NOTE, "$N(r)$: partículas dentro del círculo de radio $r$")),
        (516, fractal[1], chart()),
        (668, fractal[1], level(1594, 48, INK, f"pendiente: $d_f = {decimal(slope, 2)}$")),
        (688, fractal[1], level(1644, 36, INK, "entre una línea y una superficie: dimensión no entera")),
        (700, fractal[1], level(1690, 29, GREY, "valor de referencia de la DLA en 2D: $d_f approx 1\",\"71$ #h(4pt) · #h(4pt) 12#sym.space.thin;000 partículas")),
        (life[0], life[1], level(66, 53, INK, "Partículas con vida finita")),
        *((LIFE_FROM[k], life[1], life_words(k)) for k in dla_sim.LIVES),
        (820, life[1], level(1070, 40, RED, "$p_\"desaparecer\" = lambda\\/R^2$ por paso #h(14pt) $=>$ #h(14pt) vida media $= R^2\\/lambda$ pasos")),
        (832, life[1], level(1121, 28, GREY, "$R$: radio del círculo de lanzamiento (línea discontinua) · $lambda = 0$: sin desaparición")),
        (856, life[1], level(1244, 38, INK, "cuanto mayor es $lambda$, menos partículas llegan")),
        (864, life[1], level(1290, 38, INK, "al interior: solo crecen las ramas cercanas al círculo")),
        (872, life[1], level(1336, 38, INK, "y la dimensión fractal disminuye")),
        (896, life[1], level(1462, 27, GREY, "cada simulación para en 5#sym.space.thin;000 partículas o cuando una rama toca el círculo")
         + level(1498, 27, GREY, f"$d_f$ efectiva, ajustada con $r$ de {LIFE_FIT[0]} a {LIFE_FIT[1]}: media ± desviación de {dla_sim.SEEDS} simulaciones")),
    ]  # fmt: skip


def life_words(life: int) -> str:
    """The launch circle of one panel and the dimension of its eight runs."""
    found = [
        dla_sim.dimension(runs()[f"life_{life}_{seed}"], *LIFE_FIT)[0]
        for seed in range(dla_sim.SEEDS)
    ]
    mean, spread = np.mean(found), np.std(found, ddof=1)
    x, y = LIFE_AT[life]
    words = f"$lambda = {life} #h(30pt) d_f = {decimal(mean, 2)} plus.minus {decimal(spread, 2)}$"
    return circle(np.array([x, y]), 187, DASH) + level(y + 187 + 36, 36, INK, words, x)


def chart_at(radius: np.ndarray | float, count: np.ndarray | float) -> np.ndarray:
    """Page position on the chart of N(r), both axes logarithmic."""
    x = 388 + 390 * (np.log10(radius) - 1)
    y = 1356 - 121 * (np.log10(count) - 2)
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


def chart() -> str:
    """Axes, and the slopes of a line and of a surface from the first point."""
    xs = [(chart_at(10**p, 1)[0], f"$10^{p}$") for p in (1, 2)]
    ys = [(chart_at(1, 10**p)[1], f"$10^{p}$") for p in (2, 3, 4)]
    title = "$bold(r)$ (sitios de la red)"
    marks = [axes(xs, ys, title, "$bold(N(r))$", (96, 1268), CHART)]
    for value in (d * 10.0**p for p in range(5) for d in range(2, 10)):
        x, y = chart_at(value, value)
        if CHART.left < x < CHART.right:
            marks.append(rule(x, CHART.base, x, CHART.base + 5, INK, 1.2))
        if CHART.top < y < CHART.base:
            marks.append(rule(CHART.left - 5, y, CHART.left, y, INK, 1.2))
    first = dla_sim.within(runs()["sites"], np.array([FIT[0]]))[0]
    ends = np.array([FIT[0], 100])
    for power, dash, name in (
        (2, "(7pt, 4pt)", "superficie"),
        (1, "(1.5pt, 4pt)", "línea"),
    ):
        line = chart_at(ends, first * (ends / FIT[0]) ** power)
        marks.append(curve(line, "#8A8A8A", 1.8, dash))
        x, y = line[-1]
        marks.append(level(y + 8, 29, GREY, f"{name}, $d = {power}$", x + 8, "left"))
    return "".join(marks)


def shot(page: np.ndarray, frame: int) -> None:
    """The copper aggregate, seen from the side and then from above."""
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        picture = np.asarray(image.convert("RGB"), dtype=page.dtype)
    opacity = smooth((frame + 1) / 10) * smooth((272 - frame) / 9)
    square = page[PICTURE : PICTURE + 1080]
    square += opacity * (picture - square)


def walker(frame: int) -> str:
    """The walk so far, its start and the particle, red once it sticks."""
    path = 540 + 8 * runs()["walk_path"] * np.array([1, -1])
    step = round(smooth((frame - 296) / (STUCK - 296)) * (len(path) - 1))
    trail = 0.7 - 0.55 * smooth((frame - STUCK) / (503 - STUCK))
    marks = [circle(path[0], 5, f'fill: rgb("{BLUE}")')]
    if step:
        marks.append(curve(path[: step + 1], faded(BLUE, trail), 1.5))
    if frame < STUCK:
        marks.append(circle(path[step], 5, f'fill: rgb("{BLUE}")'))
    else:
        x, y = path[-1]
        marks.append(curve(np.array([(x - 4.5, y), (x + 4.5, y)]), "#C4281C", 9))
    ink = faded(GREY, shown(frame, 300, ramp=10))
    count = level(1524, 34, ink, f"pasos de esta partícula: {grouped(step)}")
    return "".join(marks) + count


def measure(frame: int) -> str:
    """The circle that opens, its count, the points of the chart and the fit."""
    sites = runs()["sites"]
    first, last = FIT
    radius = first * (last / first) ** smooth((frame - 528) / 118)
    inside = dla_sim.within(sites, np.array([round(radius)]))[0]
    marks = [
        circle(np.array([540, 480]), 1.6 * radius, f'stroke: 2.6pt + rgb("{BLUE}")'),
        level(866, 38, BLUE, f"$r = {radius:.0f}$ #h(28pt) $N(r) =$ {grouped(inside)}"),
    ]
    radii = np.geomspace(first, last, 27)
    counts = dla_sim.within(sites, radii)
    for r, n in zip(radii, counts, strict=True):
        if r <= radius * 1.0001:
            marks.append(circle(chart_at(r, n), 5.5, f'fill: rgb("{BLUE}")'))
    if drawn := smooth((frame - 642) / 92):
        slope, start = dla_sim.dimension(sites, *FIT)
        ends = np.array([first, first * (last / first) ** drawn])
        marks.append(curve(chart_at(ends, 10**start * ends**slope), RED, 3.4))
    return "".join(marks)


def lives(page: np.ndarray, frame: int, opacity: float) -> None:
    """Four aggregates that grow together, each at an even pace of its radius."""
    for life, start in LIFE_FROM.items():
        sites = runs()[f"life_{life}_{LIFE_SHOWN[life]}"]
        share = min(max(frame - start, 0) / (LIFE_GROWN - start), 1)
        count = round(len(sites) * share**1.6)
        if count:
            layer = aggregate(sites[:count], len(sites), 375, False)
            paste(page, layer, LIFE_AT[life], opacity)


def paint(frame: int, words: list[tuple[int, int, str]]) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    ramp = RAMP * FPS
    if frame < 272:
        shot(page, frame)
    if opacity := shown(frame, 272, 503, ramp):
        paste(page, walked(), (540, 540), opacity)
        typeset.stamp(page, typeset.layer(walker(frame)), opacity)
    if opacity := shown(frame, 506, 751, ramp):
        paste(page, whole(), (540, 480), opacity)
    if opacity := shown(frame, 516, 751, ramp):
        typeset.stamp(page, typeset.layer(measure(frame)), opacity)
    if opacity := shown(frame, 756, LAST, ramp):
        lives(page, frame, opacity)
    for start, stop, marks in words:
        if opacity := shown(frame, start, stop, ramp):
            typeset.stamp(page, still(marks), opacity)
    return np.rint(page).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    words = cues()
    return [paint(frame, words) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    runs()
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("dla", reel, __doc__, SECONDS)

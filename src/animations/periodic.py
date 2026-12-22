"""Render the periodic potential reel: `python -m animations.periodic [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import film
from animations import periodic_sim as sim
from animations import periodic_view as view
from animations.film import (
    BLUE,
    CARD,
    GREY,
    INK,
    NOTE,
    RED,
    SCENE_ENDS,
    Frame,
    axes,
    decimal,
    high,
    low,
    on_page,
)  # fmt: skip
from animations.marks import area, circle, curve, faded, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

CHART = Frame()
EXTENDED, REDUCED = Frame(150, 630, 1268), Frame(698, 982, 1268)
TOP = 40  # eV, of the energy axes
PURPLE = "#4B2A86"
FAINT = "#B4B4B4"
WAVES = (
    (1, 11.9),
    (3, 13.3),
    (5, 14.7),
    (9, 15.97),
    (15, 17.33),
)  # and when each comes
SWEEP = 20.15, 21.16
WORDS_GO = 18.8, 29.8  # just ahead of the two cuts
K = np.linspace(-1, 1, 201)
X = np.linspace(-1.5, 1.5, 241)


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    gaps_end = SCENE_ENDS[1]
    strongest = 2 * abs(sim.FORM[1]) * sim.HARTREE
    return [
        (0.65, 3.4, low("lr([-inline(1/2) nabla^2 med + med V(upright(bold(r)))], size: #180%) psi = epsilon thin psi", 66,
                        "hasta ahora $V = 0$: #h(6pt) el electrón libre, una onda plana", 1617, 1700)),
        (3.65, 6.1, low("V(upright(bold(r)) + upright(bold(T))_n) = V(upright(bold(r)))", 66,
                        "los iones forman una red: #h(6pt) el potencial se repite", 1617, 1700)),
        (*CARD, level(942, 111.6, INK, "*El electrón en un*")
         + level(1030, 65.7, RED, "potencial periódico")),
        (8.35, 10.6, low("psi = scripts(inline(sum))_q thin C_q thin e^(i q x), quad quad V = scripts(inline(sum))_G thin V_G thin e^(i G x)", 55,
                         "ondas planas para la función, la red recíproca para el potencial", 1625, 1702)),
        (11.9, 15.5, high("(epsilon_(k-G)^0 - epsilon) C_(k-G) + scripts(inline(sum))_(G') thin V_(G'-G) C_(k-G') = 0", 47,
                          "la ecuación central: #h(6pt) solo se mezclan ondas que difieren en un $G$", 1122, 1197)),
        (15.6, WORDS_GO[0], high("(tilde(H) - epsilon bb(1)) tilde(C) = 0", 50,
                                 "$N$ ondas planas: #h(6pt) teóricamente $N -> infinity$, computacionalmente $N$ es finito", 1122, 1197)),
        (19, gaps_end, extended_chart()),
        (19.3, 24.45, level(1137, 50, RED, "*la parábola libre se corta en $bold(k = n pi \\/ a)$*")
         + level(1197, 32, NOTE, "en el borde de la zona, $k$ y $k - G$ tienen la misma energía y se mezclan")),
        (22.15, gaps_end, reduced_chart()),
        (24.55, WORDS_GO[1], high("E = E^0 plus.minus |V_G| quad arrow.r.double quad E_g = 2 |V_G|", 49,
                               f"el primer gap vale {comma(sim.gap(), 2)} eV; #h(6pt) $2|V_1| = {decimal(strongest, 2)}$ eV", 1124, 1197)),
        (24.8, gaps_end, gap_mark()),
        (30.5, 35.4, low("psi_k (x) = e^(i k x) u_k (x), quad quad u_k (x + a) = u_k (x)", 54,
                         "Bloch: #h(6pt) una onda plana modulada con el periodo de la red", 1617, 1700)),
        (36.95, np.inf, density_chart()),
        (37.25, np.inf, level(1137, 50, RED, "*en $bold(k = pi \\/ a)$, dos ondas estacionarias*")
         + level(1197, 24.4, NOTE, "la de abajo junta la carga sobre los iones, la de arriba entre ellos: #h(6pt) esa es la diferencia del gap")),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        return "La ecuación central"
    if second < 30:
        return "Los gaps"
    return "Las ondas estacionarias"


def chart_x(value, frame: Frame, reach: float):
    return frame.left + (value / reach + 1) / 2 * (frame.right - frame.left)


def energy_y(energy, frame: Frame):
    return frame.base - energy / TOP * (frame.base - frame.top)


def zone_edge(order: int) -> str:
    if not order:
        return "$0$"
    sign, size = "-" if order < 0 else "", abs(order)
    return f"${sign}{size if size > 1 else ''} pi \\/ a$"


def energy_axes(
    frame: Frame, reach: int, step: int, ticks: range, x_title: str = "", size=27
) -> str:
    xs = [
        (chart_x(order, frame, reach), zone_edge(order))
        for order in range(-reach, reach + 1, step)
    ]
    ys = [(energy_y(tick, frame), f"${tick}$") for tick in ticks]
    middle = (frame.top + frame.base) / 2
    at = frame.left - (98 if x_title else 60), middle
    return axes(xs, ys, x_title, "$bold(E)$ (eV)", at, frame, size)


def band(frame: Frame, reach: float, k: np.ndarray, energy: np.ndarray, *style) -> str:
    """One band, cut where it leaves the chart."""
    fine = np.linspace(k[0], k[-1], 8 * len(k))
    energy = np.interp(fine, k, energy)
    inside = np.flatnonzero((energy <= TOP) & (energy > -1))
    runs = np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1)
    return "".join(
        curve(
            np.column_stack(
                [chart_x(fine[run], frame, reach), energy_y(energy[run], frame)]
            ),
            *style,
        )
        for run in runs
        if len(run) > 1
    )


def converging(count: int) -> str:
    """The bands that `count` plane waves give."""
    lines = (band(CHART, 1, K, energy, RED, 4) for energy in sim.bands(K, count).T[:4])
    name = f"*$bold(N = {count})$ onda{'s' * (count > 1)} plana{'s' * (count > 1)}*"
    halo = f'#text(stroke: 12pt + rgb("#FDFDFD"))[{name}]'
    return (
        "".join(lines)
        + level(1342, 34, RED, halo, 940, "right")
        + level(1342, 34, RED, name, 940, "right")
    )


def extended_chart() -> str:
    k = np.linspace(-3, 3, 361)
    guides = "".join(
        rule(x, EXTENDED.top, x, EXTENDED.base, "#CBCBCB", 1.5)
        for x in (chart_x(order, EXTENDED, 3) for order in (-2, -1, 1, 2))
    )
    return (
        guides
        + band(EXTENDED, 3, k, sim.free(k), FAINT, 2, "(11pt, 7pt)")
        + energy_axes(EXTENDED, 3, 1, range(0, 41, 5), size=22)
        + level(1259, 33, GREY, "*extendido*", (EXTENDED.left + EXTENDED.right) / 2)
    )


def reduced_chart() -> str:
    lines = (
        band(REDUCED, 1, K, energy, colour, 4)
        for energy, colour in zip(sim.bands(K).T, (RED, BLUE, PURPLE), strict=False)
    )
    ticks = [(energy_y(tick, REDUCED), "") for tick in range(0, 41, 5)]
    xs = [(chart_x(order, REDUCED, 1), zone_edge(order)) for order in (-1, 0, 1)]
    name = level(1259, 33, GREY, "*reducido*", (REDUCED.left + REDUCED.right) / 2)
    return "".join(lines) + axes(xs, ticks, frame=REDUCED, size=25) + name


@lru_cache(maxsize=1)
def dots() -> tuple[np.ndarray, np.ndarray]:
    k = np.linspace(-3, 3, 362)  # an even count, so that none falls on a zone edge
    energy = sim.extended(k[1:-1])
    inside = energy <= TOP
    x = chart_x(k[1:-1][inside], EXTENDED, 3)
    return x, energy_y(energy[inside], EXTENDED)


def central_chart() -> str:
    return energy_axes(CHART, 1, 1, range(0, 41, 10), "$bold(k)$") + band(
        CHART, 1, K, sim.free(K), "#D2D2D2", 2
    )


def swept(second: float) -> str:
    """The bands in their own zones, dot by dot from the left."""
    x, y = dots()
    start, stop = SWEEP
    reach = -3 + 6 * (second - start) / (stop - start)
    done = x <= chart_x(reach, EXTENDED, 3)
    style = f'fill: rgb("{RED}")'
    return "".join(circle(at, 2.3, style) for at in np.column_stack([x, y])[done])


def gap_mark() -> str:
    first, second = sim.bands(np.array([1.0]))[0, :2]
    x, low_y, high_y = 971, energy_y(first, REDUCED) - 5, energy_y(second, REDUCED) + 5
    heads = "".join(
        area(np.array([(x, tip), (x - 5, tip + way * 8), (x + 5, tip + way * 8)]), INK)
        for tip, way in ((high_y, 1), (low_y, -1))
    )
    name = level((low_y + high_y) / 2 + 9, 33, INK, "$bold(E_g)$", 956, "right")
    return rule(x, high_y + 6, x, low_y - 6, INK, 2.2) + heads + name


def density_chart() -> str:
    def across(x):
        return chart_x(x, CHART, 1.5)

    def line(heights: np.ndarray, colour: str, width: float) -> str:
        return curve(np.column_stack([across(X), heights]), colour, width)

    ions = "".join(
        circle(
            (across(x), 1720), 12, f'fill: rgb("#B0B0B0"), stroke: 1.6pt + rgb("{INK}")'
        )
        for x in (-1, 0, 1)
    )
    ticks = [(across(x), name) for x, name in ((-1, "$-a$"), (0, "$0$"), (1, "$a$"))]
    return (
        axes(ticks, [], "$bold(x)$", "$bold(|psi|^2)$", (132, 1507))
        + ions
        + line(1671 - 175 * sim.potential(X), PURPLE, 2.6)
        + line(1613 - 135.2 * sim.edge_density(X, 1), BLUE, 4)
        + line(1613 - 135.2 * sim.edge_density(X, 0), RED, 4)
        + level(1305, 27, RED, "*banda 1: en los iones*", 176, "left")
        + level(1305, 27, BLUE, "*banda 2: entre ellos*", 946, "right")
        + level(1641, 28, PURPLE, "$V(x)$", 946, "right")
    )


def moving(second: float) -> list[tuple[float, str]]:
    """Marks that change with the frame, as (opacity, marks)."""
    central_end, gaps_end = SCENE_ENDS
    parts = []
    if second < central_end and (opacity := on_page(second, 11.75, np.inf)):
        parts.append((opacity, central_chart()))
    ends = [start for _, start in WAVES[1:]] + [np.inf if second < central_end else 0]
    for (count, start), stop in zip(WAVES, ends, strict=True):
        if opacity := on_page(second, start, stop):
            parts.append((opacity, converging(count)))
    if second > SWEEP[0] and (opacity := on_page(second, 19, gaps_end)):
        parts.append((opacity, swept(second)))
    looks = {
        "free": ("$bold(|e^(i k x)|^2)$", GREY),
        "wells": ("$bold(V(x))$", PURPLE),
    }
    for key, (x, y), grown in view.labels(second):
        if grown:
            name, colour = looks[key]
            size = 42 * grown
            parts.append((1, level(y + size / 3, size, faded(colour, grown), name, x)))
    return parts


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        scene = view.row(second)
        images.append(film.compose(second, scene, title(second), cues, moving(second)))
    return images


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("periodic", reel, __doc__)

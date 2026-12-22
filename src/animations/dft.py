"""Render the density functional reel: `python -m animations.dft [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import canvas, dft_sim, film, orbital_view, typeset
from animations.canvas import between
from animations.film import BLUE, GREY, INK, NOTE, RED, Frame, axes, decimal
from animations.marks import area, circle, curve, rule
from animations.orbital_view import ball, lobes
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import paint_all

FIRST_CUT = 240  # frame
CHART = Frame()

# Electrons per cubic bohr on the drawn surfaces.
VALENCE, INNER = 0.05, 3
CLOSE = 180  # pixels per bohr, of the neon that opens the film
NEON = (540, 780)

# The orbitals of neon: where they stand, when they grow, and at which value of
# the wave function their surface lies.
SPREAD = 91.5  # pixels per bohr
WAVE, LOBE = 0.12, 0.36
ORBITALS = {
    (1, 0): ("1s", 194, (251, 276)),
    (2, 0): ("2s", 523, (294, 320)),
    (2, 1): ("2p", 877, (335, 362)),
}
ROW, SMALL_ROW, SMALLER = 874, 592, 0.503
ABOVE = np.radians(20)

TURNS = 38  # end of the axis
MOST, LEAST = 3, -8  # powers of ten

ATOMS = {
    "He": (345, (582, 604), (590, 614), RED),
    "Be": (470, (606, 626), (621, 645), "#806517"),
    "Ne": (596, (618, 640), (651, 676), BLUE),
    "Ar": (744, (640, 664), (682, 707), "#4B2080"),
}
ROW_SCALE = 38.4  # pixels per bohr
NEAREST, FARTHEST = 0.01, 6.0  # bohr
PEAK = 1304  # page height of the maximum of a curve
NAMES = {"He": (0.57, 0), "Be": (0.36, 0), "Ne": (0.095, 0), "Ar": (0.235, 0)}

# Hartree. Exact means without relativity, for a nucleus at rest.
EXACT = {"He": -2.9037, "Be": -14.6674, "Ne": -128.9376, "Ar": -527.54}
HARTREE_FOCK = {"He": -2.8617, "Be": -14.5730, "Ne": -128.5471, "Ar": -526.8175}
NIST = -128.233  # LDA energy of neon
BARS = {"He": 924, "Be": 940, "Ne": 955, "Ar": 969}
HIGHEST, WIDTH = 1.9, 64
FILL = "#AD4B3E"


def grown(frame: float, start: float, stop: float) -> float:
    """From 0 to 1, fast at first."""
    return 1 - (1 - share(frame, start, stop)) ** 3


def share(frame: float, start: float, stop: float) -> float:
    return float(np.clip((frame - start) / (stop - start), 0, 1))


@lru_cache(maxsize=8)
def reach(name: str, density: float) -> float:
    """Radius at which the density of an atom falls to a value."""
    atom = dft_sim.solve(name)
    r = np.geomspace(1e-3, 8, 8000)
    found = dft_sim.between(atom.charge, r) / (4 * np.pi * r**2)
    return float(r[np.flatnonzero(found > density)[-1]])


@lru_cache(maxsize=4)
def wave(shell: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Radii, and the wave function of a neon shell along its axis."""
    r = np.linspace(1e-3, 5, 5000)
    factor = np.sqrt((2 * shell[1] + 1) / (4 * np.pi))
    return r, factor * dft_sim.between(dft_sim.solve("Ne").waves[shell], r) / r


@lru_cache(maxsize=4)
def edges(shell: tuple[int, int]) -> list[float]:
    """Radii of the spheres on which an s orbital reaches the drawn value."""
    r, psi = wave(shell)
    crossed = np.flatnonzero(np.diff(np.abs(psi) > WAVE))
    return [float(r[index]) for index in crossed]


@lru_cache(maxsize=1)
def lobe() -> tuple[np.ndarray, np.ndarray]:
    r, psi = wave((2, 1))
    return r, LOBE / np.maximum(np.abs(psi), 1e-9)


def heading(text: str) -> str:
    return level(82, 53, INK, text)


def note(y: float, size: float, text: str) -> str:
    return level(y, size, NOTE, text)


@lru_cache(maxsize=1)
def words() -> list[tuple[float, float, float, float, str]]:
    """Everything still: the frames it comes and goes between, and its marks."""
    neon, hydrogen = dft_sim.solve("Ne"), dft_sim.solve("H")
    turns = len(neon.energies)
    return [
        (20, 32, 97, 107, formula(1615, 70, RED, "E_0 = E lr([thin n(upright(bold(r))) thin], size: #130%)")
         + note(1702, 32, "Hohenberg y Kohn (1964): #h(4pt) la densidad lo determina todo")),
        (110, 118, 174, 184, formula(1615, 62, RED, "n(upright(bold(r))) #h(14pt) \"en vez de\" #h(14pt) Psi(upright(bold(r))_1, thin dots.h thin, upright(bold(r))_N)")
         + note(1702, 32, "el neón: #h(4pt) 10 electrones, una función de 3 variables en vez de 30")),

        (246, 258, 569, 570, heading("Kohn-Sham")),
        (256, 264, 378, 384, formula(1618, 53, RED, "lr([ med - inline(1/2) nabla^2 med + med v_\"ext\" + v_H [n] + v_(x c) [n] ], size: #112pt) psi_i = epsilon_i thin psi_i")
         + note(1704, 32, "Kohn y Sham (1965): #h(4pt) electrones independientes en un potencial efectivo")),
        (418, 432, 558, 570, cycle_chart()),
        (426, 440, 496, 502, formula(1125, 49, RED, "n = scripts(script(sum))_i thin |psi_i|^2 #h(22pt) -> #h(22pt) v_\"ef\" [n] #h(22pt) -> #h(22pt) psi_i #h(22pt) -> #h(22pt) n")
         + note(1197, 32, f"el ciclo autoconsistente: #h(4pt) {turns} vueltas para el neón")),
        (503, 514, 558, 570, level(1138, 50, RED, "*LDA: #h(6pt) $bold(epsilon_(x c) (n))$ del gas de electrones*")
         + note(1197, 32, "intercambio de Dirac y correlación de Perdew-Zunger")),

        (569, 570, 899, 900, heading("Las capas")),
        (570, 582, 886, 896, shells_chart()),
        (586, 598, 886, 896, level(1138, 47.5, RED, "las capas, en #h(6pt) $4 pi r^2 n(r)$")
         + note(1197, 29.6, "He: una · Be y Ne: dos · Ar: tres; #h(4pt) en 3D, el core (teja) y la valencia (azul)")),

        (899, 900, 1338, 1349, heading("¿Cuánto acierta?")),
        (899, 911, 1338, 1349, errors_chart()),
        (912, 922, 1110, 1120, level(1138, 46.5, RED, f"$E_\"LDA\" (\"Ne\") = {decimal(neon.energy, 3)}$ Ha #h(8pt) (NIST: ${decimal(NIST, 3)}$)")
         + note(1197, 30.8, "el código reproduce la referencia; #h(4pt) frente a lo exacto falta la aproximación")),
        (1122, 1136, 1338, 1349, level(1138, 47, RED, f"H: #h(6pt) ${decimal(hydrogen.energy, 3)}$ Ha en vez de $-0\",\"5$")
         + note(1197, 26.4, "autointeracción: el electrón siente su propio campo · en sólidos: bandas y DOS reales")),
    ]  # fmt: skip


def across(share: np.ndarray | float) -> np.ndarray | float:
    return CHART.left + share * (CHART.right - CHART.left)


def up(share: np.ndarray | float) -> np.ndarray | float:
    return CHART.base - share * (CHART.base - CHART.top)


def power(exponent: np.ndarray | float) -> np.ndarray | float:
    """Page height of a power of ten in the chart of the cycle."""
    return up((exponent - LEAST) / (MOST - LEAST))


def cycle_chart() -> str:
    xs = [(across(turn / TURNS), str(turn)) for turn in range(0, 36, 5)]
    ys = [(power(p), f"$10^({p})$") for p in range(LEAST, MOST, 2)]
    line = power(-7)
    return (
        axes(xs, ys, "vuelta del ciclo", '$bold(|italic(E) - italic(E)_"final"|)$ (Ha)')
        + film.dashed((CHART.left, line), (CHART.right, line), GREY)
        + level(line - 12, 27, GREY, "$10^(-7)$ Ha", CHART.left + 60)
    )


@lru_cache(maxsize=1)
def cycle() -> np.ndarray:
    """Page points of the distance to the last energy, one for each turn."""
    energies = dft_sim.solve("Ne").energies
    away = np.abs(energies - energies[-1])[:-1]
    seen = away[: np.flatnonzero(away >= 10.0**LEAST)[-1] + 1]
    turns = np.arange(1, len(seen) + 1)
    return np.column_stack([across(turns / TURNS), power(np.log10(seen))])


def falling(frame: float) -> str:
    points = cycle()
    reached = len(points) * np.clip((frame - 435) / 52, 0, 1)
    if reached < 1:
        return ""
    whole = int(reached)
    line = points[:whole]
    if whole < len(points):
        step = points[whole - 1] + (reached - whole) * (
            points[whole] - points[whole - 1]
        )
        line = np.vstack([line, step])
    dot = f'fill: rgb("{RED}"), stroke: 1.2pt + rgb("{INK}")'
    marks = "".join(circle(point, 6.5, dot) for point in points[:whole])
    return (curve(line, RED, 3.5) if len(line) > 1 else "") + marks + slide(frame)


def slide(frame: float) -> str:
    """A ring that follows the finished curve down."""
    if (seen := between(frame, 494, 504)) <= 0:
        return ""
    points = cycle()
    turn = share(frame, 494, 568) * (len(points) - 1)
    at = [np.interp(turn, range(len(points)), column) for column in points.T]
    return circle(at, 13, f'stroke: 2.4pt + rgb("{INK}{round(255 * seen):02X}")')


def far(r: np.ndarray | float) -> np.ndarray | float:
    """Page position of a radius on the logarithmic axis."""
    return across(np.log(r / NEAREST) / np.log(FARTHEST / NEAREST))


def shells_chart() -> str:
    xs = [(far(10.0**p), f"$10^({p})$" if p else "$10^0$") for p in (-2, -1, 0)]
    small = [k * 10.0**p for p in (-2, -1, 0) for k in range(2, 10)]
    ticks = "".join(
        rule(far(r), CHART.base, far(r), CHART.base + 5, INK, 1.4)
        for r in small
        if r <= FARTHEST
    )
    title = "$bold(4 pi r^2 n(r))$ (escalada)"
    return ticks + axes(
        xs, [], "$bold(italic(r)) thick (bold(italic(a)_0))$", title, (110, 1507)
    )


@lru_cache(maxsize=4)
def humps(name: str) -> np.ndarray:
    """Page points of the electrons per bohr of an atom, over their maximum."""
    r = np.geomspace(NEAREST, FARTHEST, 700)
    charge = dft_sim.between(dft_sim.solve(name).charge, r)
    height = (CHART.base - PEAK) * charge / charge.max()
    return np.column_stack([far(r), CHART.base - height])


def curves(frame: float) -> str:
    marks = ""
    for name, (_, _, (start, stop), color) in ATOMS.items():
        if (seen := between(frame, start, stop)) > 0:
            marks += curve(humps(name), f"{color}{round(255 * seen):02X}", 4)
        if (seen := between(frame, start, stop)) > 0:
            at, lift = NAMES[name]
            ink = f"{color}{round(255 * seen):02X}"
            marks += level(PEAK - 6 - lift, 30, ink, f"*{name}*", far(at))
    return marks


def cursor(frame: float) -> str:
    """One radius, on the chart and around each nucleus."""
    seen = between(frame, 664, 676) - between(frame, 872, 884)
    if seen <= 0:
        return ""
    r = 0.03 * (2.4 / 0.03) ** float(np.clip((frame - 664) / 220, 0, 1))
    ink = f"{INK}{round(200 * seen):02X}"
    marks = rule(far(r), CHART.top + 10, far(r), CHART.base, ink, 2)
    for x, *_ in ATOMS.values():
        ring = f'stroke: 2pt + rgb("{ink}")'
        marks += circle((x, SMALL_ROW), r * ROW_SCALE, ring)
    return marks


def seat(name: str) -> float:
    return across(0.14 + 0.24 * list(BARS).index(name))


def errors_chart() -> str:
    xs = [(seat(name), f"*{name}*") for name in BARS]
    ys = [(up(e / HIGHEST), comma(e, 1)) for e in (0, 0.5, 1, 1.5)]
    return (
        axes(xs, ys, "", '$bold(italic(E) - italic(E)_"exacta")$ (Ha)')
        + level(1313, 30, RED, "*LDA (esta cuenta)*", CHART.left + 24, "left")
        + level(1352, 30, BLUE, "*Hartree-Fock*", CHART.left + 24, "left")
    )


def bars(frame: float) -> str:
    marks = ""
    for name, start in BARS.items():
        if (share := grown(frame, start, start + 20)) <= 0:
            continue
        x = seat(name)
        lda = dft_sim.solve(name).energy - EXACT[name]
        for side, error, color in (
            (-WIDTH, lda, RED),
            (WIDTH, HARTREE_FOCK[name] - EXACT[name], BLUE),
        ):
            top, base = up(share * error / HIGHEST), CHART.base
            corners = [(x, base), (x, top), (x + side, top), (x + side, base)]
            if side < 0:
                marks += area(np.array(corners), FILL)
            else:
                marks += curve(np.array(corners), color, 3)
            ink = f"{color}{round(255 * share):02X}"
            marks += level(top - 10, 27, ink, comma(error, 2), x + side / 2)
    return marks


def turned(frame: float) -> float:
    """How far the 2p set has turned about the vertical."""
    start = -66 - 0.12 * (frame - 380) if frame < 570 else -135 - 0.12 * (frame - 930)
    return np.radians(start)


def paint_neon(page: np.ndarray, frame: float) -> None:
    close = CLOSE * (0.98 + 0.04 * share(frame, 60, FIRST_CUT))
    size = close * grown(frame, -1, 110)
    ball(page, NEON, size * reach("Ne", VALENCE), orbital_view.SHELL)
    inner = close * grown(frame, 30, 97)
    ball(page, NEON, inner * reach("Ne", INNER), orbital_view.CORE)


def title(frame: float) -> str:
    """The name of the film, which comes slowly closer."""
    size = 0.97 + 0.03 * share(frame, 186, FIRST_CUT)
    return level(938, 87 * size, INK, "*La teoría del funcional*") + level(
        1028, 65.5 * size, RED, "de la densidad"
    )


def paint_orbitals(page: np.ndarray, frame: float) -> str:
    """The three shells of neon. Returns their labels, which shrink with them."""
    away = between(frame, 390, 418)
    zoom = (0.96 + 0.04 * share(frame, 246, 390)) * (1 - (1 - SMALLER) * away)
    y = ROW + (SMALL_ROW - ROW) * away
    opacity = 1 - between(frame, 558, 570)
    labels = ""
    for shell, (name, x, (start, stop)) in ORBITALS.items():
        size = zoom * grown(frame, start, stop)
        if size <= 0.02:
            continue
        x = 540 + zoom * (x - 540)
        if shell == (2, 1):
            lobes(page, (x, y), SPREAD * size, lobe(), turned(frame), ABOVE, opacity)
        elif shell == (2, 0):
            inner, _, outer = edges(shell)
            ball(page, (x, y), SPREAD * size * outer, orbital_view.BLUE, opacity)
            ball(page, (x, y), SPREAD * size * inner, orbital_view.INNER, opacity)
        else:
            ball(
                page,
                (x, y),
                SPREAD * size * edges(shell)[-1],
                orbital_view.RED,
                opacity,
            )
            ball(page, (x, y), 9 * size, orbital_view.SEED, opacity)
        value = decimal(dft_sim.solve("Ne").levels[shell], 2)
        text = f"*{name}* #h(0.2em) $bold(epsilon = {value})$"
        labels += level(
            y + zoom * 236, 40 * zoom * grown(frame, start + 3, stop + 3), INK, text, x
        )
    return labels


def paint_atoms(page: np.ndarray, frame: float) -> str:
    """The four atoms in a row, to one scale. Returns their names."""
    opacity = 1 - between(frame, 886, 896)
    names = ""
    for name, (x, (start, stop), *_) in ATOMS.items():
        size = grown(frame, start, stop)
        if size <= 0.02:
            continue
        at, scale = (x, SMALL_ROW), ROW_SCALE * size
        ball(page, at, scale * reach(name, VALENCE), orbital_view.SHELL, opacity)
        if name == "He":
            ball(page, at, 5 * size, orbital_view.DARK, opacity)
        else:
            ball(page, at, scale * reach(name, INNER), orbital_view.CORE, opacity)
        names += level(728, 31 * grown(frame, start + 8, stop + 8), INK, f"*{name}*", x)
    return names


def moving(page: np.ndarray, frame: int) -> list[tuple[float, str]]:
    """Paint the solid figures and return the marks that change, with opacities."""
    if frame < FIRST_CUT:
        paint_neon(page, frame)
        film.veil(page, between(frame, 186, 196), 735, 1200)
        return [(between(frame, 186, 196), title(frame))]
    if frame < 570:
        labels = paint_orbitals(page, frame)
        return [(1 - between(frame, 558, 570), labels + falling(frame))]
    if frame < 897:
        names = paint_atoms(page, frame)
        return [(1 - between(frame, 886, 896), names + curves(frame) + cursor(frame))]
    opacity = 1 - between(frame, 1338, 1349)
    size = SPREAD * grown(frame, 898, 936)
    lobes(page, (540, SMALL_ROW), size, lobe(), turned(frame), ABOVE, opacity)
    return [(opacity, bars(frame))]


def painted(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    changing = moving(page, frame)
    for start, seen, leaving, gone, marks in words():
        opacity = between(frame, start, seen) - between(frame, leaving, gone)
        if opacity > 0:
            typeset.stamp(page, film.still(marks), opacity)
    for opacity, marks in changing:
        if opacity > 0 and marks:
            typeset.stamp(page, typeset.layer(marks), opacity)
    return np.rint(page).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    # The workers inherit the atoms instead of solving them again.
    words()
    for name in ATOMS:
        dft_sim.solve(name)
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("dft", reel, __doc__)

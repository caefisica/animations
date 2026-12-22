"""Render the bonding reel: `python -m animations.bonding [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import bonding_sim as sim
from animations import bonding_view as view
from animations import film
from animations.bravais_view import path
from animations.canvas import between
from animations.film import GREY, INK, NOTE, RED, dashed, high, low
from animations.marks import circle, curve, faded, rule
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

PURPLE = "#4F2280"
CARD = 6.25, 7.9
FRAME = film.Frame()

SALT_X, SALT_Y = 93.7, (1578, 28.1)  # page pixels per r0, and of alpha
SALT_CHART = 13.6, 19.87
SPHERES = [412, 420, 435, 450, 465, 480], [1, 1.4, 4.3, 6.6, 7.7, 8.0]
CUBES = [483, 495, 517], [1, 5, 8.4]

ARGON_X, ARGON_Y = (235, 239), (1458, 2496)  # page pixels per angstrom and eV
ARGON_CHART = 27.1, 32.45
ARGON_CURVE = [830, 835, 840, 850, 860, 866], [3.3, 3.9, 4.35, 5.45, 6.3, 6.5]

KINDS = {
    "covalente": ("#3F63A8", 309),
    "metálico": ("#967F37", 447),
    "iónico": ("#A8463E", 572),
    "puente H": ("#468F7D", 737),
    "van der Waals": ("#6C4894", 913),
}
COHESION = [  # Kittel, eV per atom
    ("W", 8.90, 2, "metálico"),
    ("diamante", 7.37, 2, "covalente"),
    ("Si", 4.63, 2, "covalente"),
    ("Cu", 3.49, 2, "metálico"),
    ("NaCl", 3.28, 2, "iónico"),
    ("Na", 1.11, 2, "metálico"),
    ("hielo", 0.58, 2, "puente H"),
    ("Ar", 0.080, 3, "van der Waals"),
    ("Ne", 0.020, 3, "van der Waals"),
]
DECADE, HUNDREDTH = 227, 247  # page pixels per decade, and x of 0.01 eV


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    return [
        (0.7, 3.4, low("U(r) = -A/r^n + B/r^m, quad quad m > n", 60, "atracción de lejos;#h(0.7em)de cerca, la repulsión de Pauli")),
        (3.6, 6.15, low("U_0 = -A/r_0^n (1 - n/m)", 60, "la energía de cohesión:#h(0.7em)lo que cuesta separarlos")),
        (*CARD, level(942, 111.6, INK, "*Tipos de enlace*")
         + level(1026, 65.7, RED, "y energía de cohesión")),
        (8.5, 12.7, low("U_i = scripts(sum)_(j eq.not i) (lambda upright(e)^(-r_(i j) \\/ rho) plus.minus q^2/(4 pi epsilon_0 r_(i j)))", 54,
                        "Na#super[+] y Cl#super[−], sumados esfera a esfera alrededor de un Na")),
        (*SALT_CHART, salt_axes()),
        (13.8, 15.75, said("*por esferas, la suma salta y no converge*", 48.5, INK, "cada capa nueva trae muchas cargas del mismo signo")),
        (15.9, 17.8, said("por cubos neutros (Evjen):#h(0.7em)$alpha = 1\",\"7476$", 45, RED, "las cargas de caras, aristas y esquinas cuentan ½, ¼ y ⅛")),
        (17.9, 19.73, high("U_0 = -(alpha e^2)/(4 pi epsilon_0 r_0) (1 - rho/r_0) = -7\",\"91\" eV\"", 47,
                          "$rho = 0\",\"321$ Å, del módulo de compresibilidad · Born-Haber: 8,16 eV")),
        (20.35, 22.5, level(1630, 33.2, INK, "*cada átomo: su nube, atada al núcleo como por un resorte*")
         + level(1705, 33, NOTE, "el dipolo fluctúa (cuántico: punto cero), en cualquier dirección")),
        (22.7, 25.2, formula(1587, 47, RED, "H_12 tilde.eq -(2 e^2 x_1 x_2)/R^3 quad arrow.r.double quad Delta U = -(planck omega_0)/8 ((2 e^2)/(C R^3))^2")
         + level(1719, 26.5, NOTE, "acopladas, las nubes fluctúan juntas: baja la energía de punto cero (London, $-1\\/R^6$)")),
        (23.4, 25.2, said("Ar:#h(0.7em)$C_6 = 53$ u.a. (London)#h(0.6em)frente a 64,3", 45, RED, "$C_6 = ¾ planck omega_0 alpha^2$, con la polarizabilidad y la ionización medidas")),
        (25.4, 26.6, low("U(r) = 4 epsilon [(sigma/r)^12 - (sigma/r)^6]", 54,
                         "el $-1\\/r^6$ de London más la repulsión de Pauli: el argón sólido, fcc")),
        (27.6, 29.75, said("$U\\/N = 2 epsilon [A_12 (sigma\\/R)^12 - A_6 (sigma\\/R)^6]$", 47, RED,
                           "sumas de red fcc: $A_12 = 12\",\"13$, $A_6 = 14\",\"45$ $arrow.r$ $R_0 = 1\",\"09 sigma$, $U_0 = -8\",\"61 epsilon$")),
        (*ARGON_CHART, argon_axes()),
        (30.15, 32.37, said("Ar:#h(0.7em)$R_0 = 3\",\"71$ Å,#h(0.6em)$U_0 = -0\",\"090$ eV", 45, RED, "experimental: 3,76 Å y −0,080 eV por átomo")),
        (30.6, ARGON_CHART[1], measured()),
        (33.1, 36, level(1635, 47, RED, "*enlace covalente:#h(0.7em)sp#super[3], direccional y fuerte*")
         + level(1707, 33, NOTE, "el diamante: cada C con cuatro vecinos a 1,54 Å")),
        (37.3, np.inf, said("*de 0,02 eV (Ne) a 8,9 eV (W)*", 47, INK, "la cohesión ordena los puntos de fusión, la dureza y la volatilidad")),
        (37.1, np.inf, scale()),
    ]  # fmt: skip


def said(text: str, size: float, colour: str, note: str) -> str:
    """A sentence and its note between the scene and the chart."""
    return level(1137, size, colour, text) + level(1197, 32, NOTE, note)


def salt_axes() -> str:
    zero, unit = SALT_Y
    ys = [(zero - unit * value, comma(value, 1)) for value in np.arange(-5, 10.1, 2.5)]
    xs = [(FRAME.left + SALT_X * value, str(value)) for value in range(0, 9, 2)]
    line = zero - unit * sim.MADELUNG
    return (
        film.axes(xs, ys, "radio de lo sumado ($bold(r_0)$)", "$bold(alpha)$ parcial")
        + dashed((FRAME.left, line), (FRAME.right, line), "#A85A58")
        + level(1510, 27, RED, '$alpha = 1","7476$', 881)
    )


@lru_cache
def sums() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radii, partial = sim.by_spheres(9)
    return radii, partial, np.array([sim.by_cubes(reach) for reach in range(1, 10)])


def drawn(radii: np.ndarray, values: np.ndarray, front: float, colour: str, dot: float):
    """The sums up to a radius, cut at the frame of the chart."""
    zero, unit = SALT_Y
    along = np.linspace(radii[0], front, 1500)
    heights = zero - unit * np.interp(along, radii, values)
    inside = (heights > FRAME.top) & (heights < FRAME.base)
    marks = ""
    for part in np.split(np.arange(len(along)), np.flatnonzero(np.diff(inside)) + 1):
        if inside[part[0]] and len(part) > 1:
            x = FRAME.left + SALT_X * along[part]
            marks += curve(np.stack([x, heights[part]], axis=1), colour, 2.5)
    for radius, value in zip(radii, values, strict=True):
        y = zero - unit * value
        if radius <= front and FRAME.top < y < FRAME.base:
            at = FRAME.left + SALT_X * radius, y
            marks += circle(at, dot, f'fill: rgb("{colour}")')
    return marks


def salt_curves(frame: float) -> str:
    radii, partial, cubes = sums()
    marks = drawn(radii, partial, path(frame, *SPHERES), "#8E8E8E", 4)
    marks += level(1345, 30, faded(GREY, between(frame, 420, 432)), "*esferas*", 743)
    if frame > CUBES[0][0]:
        marks += drawn(np.arange(1, 10), cubes, path(frame, *CUBES), RED, 8)
        name = faded(RED, between(frame, 483, 495))
        marks += level(1707, 30, name, "*cubos (Evjen)*", 519)
    return marks


def argon_at(distance: float, energy: float) -> tuple[float, float]:
    return (
        ARGON_X[0] + ARGON_X[1] * (distance - 3.5),
        ARGON_Y[0] - ARGON_Y[1] * energy,
    )


def argon_axes() -> str:
    xs = [(argon_at(r, 0)[0], comma(r, 1)) for r in np.arange(3.5, 6.6, 0.5)]
    ys = [(argon_at(0, u)[1], comma(u, 2)) for u in (0.05, 0, -0.05, -0.1)]
    zero = ARGON_Y[0]
    return film.axes(xs, ys, "_R_ (Å)", "_U\\/N_ (eV)") + dashed(
        (FRAME.left, zero), (FRAME.right, zero), "#C4C4C4"
    )


def argon_curve(frame: float) -> str:
    distances = np.linspace(3.2, path(frame, *ARGON_CURVE), 300)
    x, y = argon_at(distances, sim.argon(distances))
    inside = y > FRAME.top
    marks = curve(np.stack([x, y], axis=1)[inside], PURPLE, 5)
    if grown := between(frame, 868, 880):
        lowest = argon_at(*sim.argon_minimum())
        marks += circle(lowest, 11 * grown, f'fill: rgb("{PURPLE}")')
    return marks


def measured() -> str:
    x, y = argon_at(3.76, -0.080)
    corners = np.array([(0, -13), (13, 0), (0, 13), (-13, 0), (0, -13), (13, 0)])
    return curve(corners + (x, y), INK, 2.5) + level(1701, 27, INK, "experimento", 393)


def scale() -> str:
    """The logarithmic axis of the cohesive energies and the kinds of bond."""
    base, right = 1749, 960
    marks = rule(HUNDREDTH, base, right, base, INK, 2)
    for decade, name in enumerate(("0,01", "0,1", "1", "10")):
        x = HUNDREDTH + DECADE * decade
        marks += rule(x, base, x, base + 8, INK, 2) + level(1782, 27, INK, name, x)
        for step in range(2, 10):
            minor = x + DECADE * np.log10(step)
            if minor < right:
                marks += rule(minor, base, minor, base + 5, INK, 1.2)
    marks += level(1828, 34, INK, "*energía de cohesión (eV por átomo)*", 603)
    for kind, (colour, x) in KINDS.items():
        marks += level(1248, 28, colour, f"*{kind}*", x)
    return marks


def bars(frame: float) -> str:
    marks = ""
    for i, (name, energy, digits, kind) in enumerate(COHESION):
        start = 1122 + 10.5 * i
        grown = between(frame, start, start + 28)
        if not grown:
            continue
        y, left = 1299 + 52 * i, HUNDREDTH + 18
        stop = HUNDREDTH + DECADE * (np.log10(energy) + 2)
        stop = left + grown * (stop - left)
        middle = curve(np.array([[left, y], [stop, y]]), KINDS[kind][0], 33)
        marks += middle + level(
            y + 10, 30, faded(INK, grown), f"*{name}*", 250, "right"
        )
        value = comma(energy, digits)
        marks += level(y + 9, 27, faded(NOTE, grown), value, stop + 10, "left")
    return marks


def push(frame: float) -> str:
    """What the atoms do to each other, by the sign of the force."""
    marks = ""
    for start, stop, name, colour in (
        (58, 138, "atracción", RED),
        (139, 171, "repulsión (Pauli)", "#2C5CB0"),
        (173, 208, "atracción", RED),
        (210, 232, "repulsión (Pauli)", "#2C5CB0"),
    ):
        shown = between(frame, start, start + 6) * (1 - between(frame, stop - 5, stop))
        if shown:
            marks += level(567, 44, faded(colour, shown), f"*{name}*")
    return marks


def title(second: float) -> str:
    """The name of the scene, which changes with it."""
    names = "Enlace iónico", "Van der Waals", "La escala de la cohesión"
    changes = view.CUTS[1] / FPS, view.CUTS[3] / FPS
    return names[np.searchsorted(changes, second, side="right")]


def moving(second: float) -> list[tuple[float, str]]:
    """The arrows' names and the curves, as (opacity, marks)."""
    frame = FPS * second
    for (start, stop), marks in ((SALT_CHART, salt_curves), (ARGON_CHART, argon_curve)):
        if start < second < stop:
            return [(film.on_page(second, start, stop), marks(frame))]
    return [(1, push(frame) if frame < 240 else bars(frame))]


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    return [
        film.compose(
            second, view.picture(second), title(second), cues, moving(second),
            top=0, card=CARD, titled=8.35,
        )
        for second in (frame / FPS for frame in frames)
    ]  # fmt: skip


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("bonding", reel, __doc__)

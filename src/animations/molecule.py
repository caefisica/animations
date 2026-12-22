"""Render the diatomic molecule reel: `python -m animations.molecule [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import film
from animations import molecule_sim as sim
from animations import molecule_view as view
from animations.canvas import between
from animations.film import BLUE, GREY, INK, NOTE, RED, dashed, high, low
from animations.marks import area, circle, curve, faded, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

PURPLE = "#4F2280"
CARD = 6.2, 7.95
FRAME = film.Frame(left=142)
LEVELS = 12.75, 18.95
DENSITY = 26.2, 30.0
ENERGY = 30.05

LARGEST, SMALLEST = 299, 187  # radii of the first atom
LEVEL_Y, EV = 1605, 46  # page y of a lone atom's level, pixels per eV
AXIS_X, DENSITY_Y = (547, 193), 330  # pixels per angstrom, and per atom's peak
APART_X, ENERGY_Y = (182, 265), (1478, 39.2)

SPLIT = 909, 945  # frames in which each curve is drawn
RISES = 929, 965
PAIRED = 1236, 1273


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    return [
        (0.6, 3.4, level(1622, 53, INK, "*el átomo de hidrógeno*")
         + level(1704, 37, NOTE, "$|1⟩ = phi.alt(r) = upright(e)^(-r\\/a_0)\\/sqrt(pi a_0^3)$,#h(1.6em)$E_f = -13\",\"6$ eV")),
        (4.5, 6.4, level(1615, 47, RED, "un segundo átomo, lejos:#h(0.6em)$|2⟩$")
         + level(1692, 32, NOTE, "cada electrón, en su 1s; todavía no se ven")),
        (*CARD, level(931, 87, INK, "*La molécula diatómica*")
         + level(1026, 63, RED, "homonuclear:#h(0.9em)$upright(H)_2^+$ y $upright(H)_2$")),
        (8.4, 11.2, low("|Psi⟩ = C_1 lr(|1\\⟩) + C_2 lr(|2\\⟩)", 64, "al acercarse, el electrón puede estar en los dos átomos a la vez", 1619, 1697)),
        (12.8, 15.55, high("mat(E_0, beta; beta, E_0) vec(C_1, C_2) = E vec(C_1, C_2)", 45,
                          "$E_0 = ⟨1|H|1⟩$,#h(1.2em)$beta = ⟨1|H|2⟩ < 0$", 1098, 1206)),
        (15.6, 18.75, high("E_b = E_0 + beta, wide E_a = E_0 - beta", 47,
                          "con el solapamiento _S_, el antienlace sube más de lo que baja el enlace", 1125, 1194, note_size=31)),
        (*LEVELS, atoms()),
        (19.35, 22.1, low("Psi_b = inline(1/sqrt(2)) lr(\\( |1\\⟩ + |2\\⟩ \\), size: #150%)", 65, "enlace: las dos ondas se suman entre los núcleos", 1617, 1700)),
        (22.3, 25.15, low("Psi_a = inline(1/sqrt(2)) lr(\\( |1\\⟩ - |2\\⟩ \\), size: #150%)", 65, "antienlace: se restan; en el medio queda un plano nodal", 1617, 1700)),
        (26.3, 29.95, level(740, 36, "#A8322A", "*enlace*", 408) + level(740, 36, BLUE, "*antienlace*", 672)),
        (26.5, 29.75, high("rho_b = rho_1 + rho_2 + rho_\"enlace\", wide rho_\"enlace\" = 2 phi.alt_1 phi.alt_2", 45,
                          "en el punto medio $rho_\"enlace\" = rho_1 + rho_2$: la densidad se duplica", 1121, 1193)),
        (*DENSITY, density_axes()),
        (30.6, 41.05, high("E_plus.minus (R) = E_f + 1/R - (J plus.minus K)/(1 plus.minus S)", 47,
                          "$upright(H)_2^+$:#h(0.5em)$R_e = 1\",\"32$ Å,#h(0.4em)$D_e = 1\",\"76$ eV#h(0.5em)·#h(0.5em)exacto: 1,06 Å, 2,79 eV", 1090, 1200)),
        (ENERGY, np.inf, energy_axes()),
        (41.15, np.inf, level(1123, 47, RED, "*H#sub[2]: dos electrones en el mismo enlace*")
         + level(1190, 31, NOTE, "CI en STO-3G:#h(0.4em)$R_e = 0\",\"73$ Å#h(0.5em)·#h(0.5em)exacto: 0,74 Å, $D_e = 4\",\"75$ eV")),
    ]  # fmt: skip


def atoms() -> str:
    """The level of each atom on its own."""
    marks = ""
    for left, right, name in ((173, 340, "$|1⟩$"), (757, 923, "$|2⟩$")):
        middle = (left + right) / 2
        marks += rule(left, LEVEL_Y, right, LEVEL_Y, INK, 5)
        marks += level(LEVEL_Y + 43, 34, INK, name, middle)
    return marks + level(1572, 28, NOTE, '$E_0 = -13","6$ eV', 257)


def splitting(frame: float) -> str:
    """The levels of the molecule at the distance on the page."""
    distance = view.distance(frame)
    marks = level(1314, 37, INK, f"*_R_ = {comma(distance, 2)} Å*", 250)
    bonding, antibonding = sim.levels(distance)
    for energy, colour, name, below in (
        (antibonding, BLUE, "antienlace", -27),
        (bonding, RED, "enlace", 47),
    ):
        y = LEVEL_Y - EV * (energy - sim.ATOM)
        marks += dashed((340, LEVEL_Y), (447, y), "#A6A6A6")
        marks += dashed((648, y), (757, LEVEL_Y), "#A6A6A6")
        marks += rule(447, y, 648, y, colour, 5)
        value = comma(energy, 2)
        marks += level(y + below, 33, colour, f"*{name}#h(0.8em){value} eV*", 548)
    electron = LEVEL_Y - EV * (bonding - sim.ATOM) - 17
    return marks + circle((548, electron), 7.5, f'fill: rgb("{RED}"), stroke: 2pt')


def density_axes() -> str:
    xs = [
        (AXIS_X[0] + AXIS_X[1] * z, comma(z, 1).replace("-", "−"))
        for z in np.arange(-2, 2.1, 0.5)
    ]
    marks = film.axes(xs, [], "_z_ (Å)", "$bold(rho)$ sobre el eje", (90, 1507), FRAME)
    for side in (-1, 1):
        x = AXIS_X[0] + side * AXIS_X[1] * view.APART / 2
        corners = np.array([(x - 11, FRAME.base), (x, 1713), (x + 11, FRAME.base)])
        marks += area(corners, INK)
    return marks


@lru_cache
def profiles() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    half = view.APART / 2
    z = np.unique(np.r_[np.linspace(-2.1, 2.1, 500), -half, half])
    heights = {
        name: FRAME.base - DENSITY_Y * value
        for name, value in sim.densities(z, view.APART).items()
    }
    return AXIS_X[0] + AXIS_X[1] * z, heights


def density_curves(frame: float) -> str:
    x, heights = profiles()

    def points(name: str) -> np.ndarray:
        return np.stack([x, heights[name]], axis=1)

    marks = ""
    if shown := between(frame, 816, 830):
        ends = [(x[-1], FRAME.base), (x[0], FRAME.base)]
        marks += area(np.r_[points("shared"), ends], faded("#C0392B", 0.25 * shown))
        marks += curve(points("shared"), faded(RED, shown), 2.5)
        name = '$bold(rho_"enlace")$'
        marks += level(1663, 28, faded(RED, shown), name, 547)
    if shown := between(frame, 798, 812):
        colour = faded("#555555", shown)
        marks += curve(points("atoms"), colour, 3, "(20pt, 12pt)")
        marks += level(1378, 30, colour, "$bold(rho_1 + rho_2)$", 228)
    for name, start, colour, text, at in (
        ("bonding", 834, RED, "$bold(rho_b)$", (805, 1378)),
        ("antibonding", 852, BLUE, "$bold(rho_a)$", (805, 1702)),
    ):
        if shown := between(frame, start, start + 14):
            marks += curve(points(name), faded(colour, shown), 5)
            marks += level(at[1], 34, faded(colour, shown), text, at[0])
    return marks


def energy_at(distance: np.ndarray | float, energy: np.ndarray | float) -> tuple:
    x = APART_X[0] + APART_X[1] * (np.asarray(distance) - 0.5)
    return x, ENERGY_Y[0] - ENERGY_Y[1] * np.asarray(energy)


def energy_axes() -> str:
    xs = [(float(energy_at(r, 0)[0]), comma(r, 1)) for r in np.arange(0.5, 3.1, 0.5)]
    ys = [
        (float(energy_at(0, e)[1]), str(e).replace("-", "−")) for e in range(-6, 5, 2)
    ]
    title = '$bold(E - E_"átomos")$ (eV)'
    marks = film.axes(xs, ys, "_R_ (Å)", title, (60, 1507), FRAME)
    zero = ENERGY_Y[0]
    marks += dashed((FRAME.left, zero), (FRAME.right, zero), "#BEBEBE")
    return marks + level(zero - 13, 24, GREY, "átomos separados", 352)


@lru_cache
def curves() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    distances = np.linspace(0.42, 3.4, 260)
    bonding, antibonding = sim.levels(distances)
    paired = np.array([sim.hydrogen(distance) for distance in distances])
    return distances, bonding - sim.ATOM, antibonding - sim.ATOM, paired


def energy_curve(energy: np.ndarray, front: float, colour: str, width: float) -> str:
    distances = curves()[0]
    x, y = energy_at(distances, energy)
    kept = (distances <= front) & (y > FRAME.top)
    return (
        curve(np.stack([x, y], axis=1)[kept], colour, width) if kept.sum() > 1 else ""
    )


def energy_curves(frame: float) -> str:
    distances, bonding, antibonding, paired = curves()
    marks = ""
    for energy, front, colour, text, at, size, width in (
        (bonding, SPLIT, RED, "$bold(upright(H)_2^+)$*, enlace*", (520, 1594), 30, 5),
        (antibonding, RISES, BLUE, "*antienlace*", (660, 1399), 30, 3.5),
        (paired, PAIRED, PURPLE, "*H#sub[2]*", (322, 1684), 35, 5),
    ):
        start, stop = front
        if frame > start:
            marks += energy_curve(
                energy, 0.4 + 3 * between(frame, start, stop), colour, width
            )
            shown = between(frame, start + 10, start + 24)
            marks += level(at[1], size, faded(colour, shown), text, at[0])
    if grown := between(frame, 949, 959):
        distance = view.distance(frame)
        x, y = energy_at(distance, sim.levels(distance)[0] - sim.ATOM)
        y = max(y, FRAME.top)
        marks += circle((x, y), 12 * grown, f'fill: rgb("{RED}"), stroke: 2pt')
        text = f"_R_ = {comma(distance, 2)} Å"
        marks += level(y - 22, 30, faded(INK, grown), text, x + 16, "left")
    if grown := between(frame, 1270, 1282):
        lowest = energy_at(distances[paired.argmin()], paired.min())
        marks += circle(lowest, 9 * grown, f'fill: rgb("{PURPLE}")')
    return marks


def names(frame: float) -> str:
    """The kets beside the two atoms of the first scene."""
    marks = ""
    centre, size = view.first_atom(frame)
    second = view.SECOND_AT, view.second_size(frame)
    for (x, y), radius, start, name in (
        (centre, size, 33, "|1⟩"),
        (*second, 152, "|2⟩"),
    ):
        shown = between(frame, start, start + 14) * (1 - between(frame, 228, 239))
        if shown:
            away = x + 1.5 * (LARGEST if frame < 98 else max(radius, SMALLEST))
            marks += level(y + 16, 48 * shown, INK, f"$bold({name})$", away)
    return marks


def title(second: float) -> str:
    """The name of the scene, which changes with it."""
    changes = view.CUTS[1] / FPS, view.CUTS[2] / FPS
    texts = "Dos niveles", "Enlace y antienlace", "La curva de energía"
    return texts[np.searchsorted(changes, second, side="right")]


def moving(second: float) -> list[tuple[float, str]]:
    """The marks that change with the frame, as (opacity, marks)."""
    frame = FPS * second
    for (start, stop), marks in ((LEVELS, splitting), (DENSITY, density_curves)):
        if start < second < stop:
            return [(film.on_page(second, start, stop), marks(frame))]
    if second > ENERGY:
        return [(1, energy_curves(frame))]
    return [(1, names(frame))] if frame < 240 else []


def render(frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    return [
        film.compose(
            second, view.picture(second), title(second), cues, moving(second),
            top=0, card=CARD, titled=8.2,
        )
        for second in (frame / FPS for frame in frames)
    ]  # fmt: skip


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("molecule", reel, __doc__)

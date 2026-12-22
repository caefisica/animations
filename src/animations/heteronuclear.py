"""Render the reel of a molecule of two unequal atoms: `python -m animations.heteronuclear [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import film
from animations import heteronuclear_sim as sim
from animations import heteronuclear_view as view
from animations.canvas import between
from animations.film import BLUE, GREY, INK, NOTE, RED, dashed, high, low
from animations.marks import area, circle, curve, faded, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

PURPLE = "#4F2280"
CARD = 6.2, 7.95
FRAME = film.Frame(left=142)
LEVELS = 12.8, 18.97
SHARES = 22.75, 29.95
ORDER = 30.2, 40.6
ENERGY = 40.75, 44.97

MIDDLE, COUPLING = 1526, 47  # page y of the mean level, pixels per unit of x
SHARE_X, SHARE_Y = (142, 202.75), (1732, 416)
APART_X, ENERGY_Y = (171, 289), (1578, 59.3)
HYDRIDE = 0.54  # x of HeH+

BONDING_Y, ANTIBONDING_Y = 1620, 1432
MOLECULES = (  # start, stop, electrons, name, order
    (30.3, 32.95, 1, "H_2^+", "inline(1/2)"),
    (33.1, 35.3, 2, "H_2", "1"),
    (35.45, 37.85, 3, "He_2^+", "inline(1/2)"),
    (38.0, 40.2, 4, "He_2", "0"),
)
HYDRIDE_DRAWN, PAIR_DRAWN = (1225, 1252), (1255, 1280)


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    return [
        (1.25, 3.85, level(1625, 54, RED, "*de H#sub[2] a una molécula AB*")
         + level(1702, 32, NOTE, "si los dos átomos son distintos, sus niveles ya no coinciden:#h(0.4em)$E_A ≠ E_B$")),
        (4.2, 6.15, low("\"B atrae más al electrón:\"#h(0.4em) E_B < E_A", 47, "la nube del enlace se le va a B", 1622, 1702)),
        (*CARD, level(931, 87, INK, "*La molécula diatómica*")
         + level(1026, 67, RED, "heteronuclear:#h(0.6em)$E_A ≠ E_B$")),
        (8.4, 11.7, low("mat(row-gap: #0.45em, E_A - E, beta; beta, E_B - E) vec(gap: #0.45em, C_A, C_B) = 0", 52,
                        "la misma matriz de H#sub[2], con los dos niveles distintos", 1590, 1710)),
        (12.75, 15.25, high("E_(a,b) = macron(epsilon) plus.minus sqrt(Delta^2 + beta^2)", 46,
                            "$macron(epsilon) = (E_A + E_B)\\/2$,#h(2em)$Delta = (E_A - E_B)\\/2 > 0$", 1123, 1194)),
        (15.3, 18.1, high("x = Delta\\/|beta|", 47, "con _x_ grande el enlace se pega al nivel de B: el electrón se va a B", 1123, 1194)),
        (19.6, 21.5, low("alpha_c = 1/sqrt(1 + x^2), wide alpha_p = x/sqrt(1 + x^2)", 57,
                         "covalencia y polaridad:#h(0.4em)$alpha_c^2 + alpha_p^2 = 1$", 1605, 1715)),
        (*SHARES, share_axes()),
        (22.9, 23.95, high("x = 0\": \"#h(0.2em)\"H\"_2\", covalente puro\"", 46, "$alpha_c = 1$: el electrón, mitad y mitad", 1123, 1194)),
        (24.18, 27.5, high("\"HeH\"^+\":\"#h(0.5em) x = 0\",\"54, #h(0.8em) alpha_c = 0\",\"88, #h(0.8em) alpha_p = 0\",\"47", 47,
                           "RHF en base mínima: 1,53 electrones en el He, 0,47 en el H", 1123, 1194)),
        (27.75, 29.93, high("x -> infinity\":  enlace iónico\"", 47, "el electrón pasa entero a B, como en Na#super[+]Cl#super[−]", 1123, 1194)),
        (30.4, 40.15, high("\"orden\" = inline(1/2) (n_b - n_a)", 47,
                           "en 3D: rojo donde la molécula junta carga entre los núcleos, azul donde la quita", 1115, 1197, note_size=28)),
        (*ORDER, order_levels()),
        *(molecule(*each) for each in MOLECULES),
        (*ENERGY, energy_axes()),
        (40.75, 44.97, level(1123, 47, RED, "*He#sub[2]: cuatro electrones, orden 0: no existe*")
         + level(1194, 31, NOTE, "HeH#super[+], con dos, sí:#h(0.4em)$R_e = 0\",\"81$ Å, $D_e = 1\",\"90$ eV#h(0.4em);(exp. 0,77 Å, 2,04 eV)")),
    ]  # fmt: skip


def splitting(frame: float) -> str:
    """The levels of A, of B and of the molecule at the x on the page."""
    x = view.gap(frame)
    upper, lower = MIDDLE - COUPLING * x, MIDDLE + COUPLING * x
    bond = COUPLING * np.hypot(1, x)
    marks = level(1311, 37, INK, f"*_x_ = {comma(x, 2)}*", 141, "left")
    percent = f"{100 * sim.share(x):.0f}"
    marks += level(
        1311, 30, RED, f"electrón del enlace en B: *{percent} %*", 950, "right"
    )
    marks += rule(172, upper, 337, upper, "#444444", 5)
    marks += level(upper - 16, 33, "#444444", "$bold(E_A)$", 255)
    marks += rule(757, lower, 920, lower, INK, 5)
    marks += level(lower + 38, 33, INK, "$bold(E_B)$", 838)
    for y, colour, name, below in (
        (MIDDLE - bond, BLUE, "antienlace", -16),
        (MIDDLE + bond, RED, "enlace", 30),
    ):
        marks += dashed((340, upper), (447, y), "#A6A6A6")
        marks += dashed((646, y), (755, lower), "#A6A6A6")
        marks += rule(449, y, 644, y, colour, 5)
        marks += level(y + below, 33, colour, f"*{name}*", 546)
    return marks


def share_at(x: np.ndarray | float, value: np.ndarray | float) -> tuple:
    return (
        SHARE_X[0] + SHARE_X[1] * np.asarray(x),
        SHARE_Y[0] - SHARE_Y[1] * np.asarray(value),
    )


def share_axes() -> str:
    xs = [(float(share_at(x, 0)[0]), comma(x, 1)) for x in np.arange(0, 4.1, 0.5)]
    ys = [(float(share_at(0, y)[1]), comma(y, 1)) for y in np.arange(0, 1.1, 0.2)]
    marks = film.axes(xs, ys, "$bold(x = Delta\\/|beta|)$", frame=FRAME)
    x = np.linspace(0, 3.99, 200)
    for value, colour, width, dashes, name, at in (
        (sim.share(x), GREY, 3, "(20pt, 12pt)", "$bold(|C_B|^2)$", (630, 1311)),
        (sim.covalency(x), RED, 5, "", "$bold(alpha_c)$", (918, 1618)),
        (sim.polarity(x), BLUE, 5, "", "$bold(alpha_p)$", (918, 1367)),
    ):
        points = np.stack(share_at(x, value), axis=1)
        marks += (
            curve(points, colour, width, dashes)
            if dashes
            else curve(points, colour, width)
        )
        marks += level(at[1], 34, colour, name, at[0])
    return marks


def share_dots(frame: float) -> str:
    """The x on the page, on each curve, and that of HeH+ while it is there."""
    x = view.gap(frame)
    marks = ""
    if shown := between(frame, 723, 741):
        across = float(share_at(HYDRIDE, 0)[0])
        ends = np.array([(across, FRAME.top), (across, FRAME.base)])
        marks += curve(ends, faded(GREY, shown), 2.5, "(3pt, 7pt)")
        marks += level(
            1703, 30, faded(INK, shown), "*HeH#super[+]*", across + 14, "left"
        )
    for value, colour in (
        (sim.covalency(x), RED),
        (sim.polarity(x), BLUE),
    ):
        marks += circle(share_at(x, value), 10, f'fill: rgb("{colour}"), stroke: 2pt')
    return marks


def order_levels() -> str:
    marks = ""
    for y, colour, name in (
        (ANTIBONDING_Y, BLUE, "antienlace"),
        (BONDING_Y, RED, "enlace"),
    ):
        marks += rule(383, y, 590, y, colour, 5)
        marks += level(y + 11, 33, colour, f"*{name}*", 370, "right")
    return marks


def arrow(x: float, y: float, up: bool) -> str:
    """An electron on its level, by its spin."""
    tip, head = (y - 38, 14) if up else (y + 38, -14)
    marks = rule(x, y + 38, x, y - 38, INK, 4)
    sides = np.array([(x - 9, tip + 1.4 * head), (x, tip), (x + 9, tip + 1.4 * head)])
    return marks + area(sides, INK)


def molecule(
    start: float, stop: float, electrons: int, name: str, order: str
) -> tuple[float, float, str]:
    """The electrons, name and bond order of one molecule."""
    places = (
        (453, BONDING_Y, True),
        (517, BONDING_Y, False),
        (453, ANTIBONDING_Y, True),
        (517, ANTIBONDING_Y, False),
    )
    marks = "".join(arrow(*place) for place in places[:electrons])
    symbol = name.replace("He", '"He"').replace("H_", '"H"_')
    marks += level(1487, 62, INK, f"$bold({symbol})$", 790)
    colour = BLUE if order == "0" else RED
    marks += level(1570, 42, colour, f'$"orden" = {order}$', 790)
    count = "1 electrón" if electrons == 1 else f"{electrons} electrones"
    return start, stop, marks + level(1638, 32, NOTE, count, 790)


def energy_at(distance: np.ndarray | float, energy: np.ndarray | float) -> tuple:
    x = APART_X[0] + APART_X[1] * (np.asarray(distance) - 0.5)
    return x, ENERGY_Y[0] - ENERGY_Y[1] * np.asarray(energy)


def energy_axes() -> str:
    xs = [(float(energy_at(r, 0)[0]), comma(r, 1)) for r in np.arange(0.5, 3.1, 0.5)]
    ys = [
        (float(energy_at(0, e)[1]), str(e).replace("-", "−")) for e in range(-2, 5, 2)
    ]
    title = '$bold(E - E_"separados")$ (eV)'
    marks = film.axes(xs, ys, "_R_ (Å)", title, (60, 1507), FRAME)
    zero = ENERGY_Y[0]
    marks += dashed((FRAME.left, zero), (FRAME.right, zero), "#BEBEBE")
    return marks + level(zero - 22, 25, "#A6A6A6", "separados", 886)


@lru_cache
def curves() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances = np.linspace(0.48, 3.19, 140)
    hydride, pair = (
        np.array([energy(float(distance)) for distance in distances])
        for energy in (sim.hydride, sim.pair)
    )
    return distances, hydride, pair


def energy_curves(frame: float) -> str:
    distances, hydride, pair = curves()
    marks = ""
    for energy, (start, stop), colour, text, at in (
        (hydride, HYDRIDE_DRAWN, RED, "*HeH#super[+]*", (533, 1690)),
        (pair, PAIR_DRAWN, PURPLE, "*He#sub[2]*", (368, 1365)),
    ):
        x, y = energy_at(distances, energy)
        seen = y > FRAME.top
        first = distances[seen][0]
        front = first + (3.2 - first) * between(frame, start, stop)
        kept = seen & (distances <= front)
        if frame > start and kept.sum() > 1:
            marks += curve(np.stack([x, y], axis=1)[kept], colour, 5)
        if shown := between(frame, start + 10, start + 24):
            marks += level(at[1], 35, faded(colour, shown), text, at[0])
    return marks


def names(frame: float) -> str:
    """The letters beside the nuclei."""
    marks = ""
    nuclei = view.along(frame, view.AT, view.NUCLEI)
    if shown := between(frame, 32, 46) * (1 - between(frame, 180, 191)):
        for x, y, name in ((*nuclei[:2], "B"), (*nuclei[2:], "A")):
            marks += level(y + 17 * shown, 50 * shown, INK, f"*{name}*", x + 385)
    if shown := between(frame, 722, 737) * (1 - between(frame, 821, 835)):
        for x, y, name in (
            (700, view.HYDRIDE_Y[0], "H"),
            (688, view.HYDRIDE_Y[1], "He"),
        ):
            marks += level(y + 12 * shown, 44 * shown, INK, f"*{name}*", x)
    return marks


def title(second: float) -> str:
    """The name of the scene, which changes with it."""
    texts = "La asimetría", "Covalencia y polaridad", "El orden de enlace"
    return texts[np.searchsorted(film.SCENE_ENDS, second, side="right")]


def moving(second: float) -> list[tuple[float, str]]:
    """The marks that change with the frame, as (opacity, marks)."""
    frame = FPS * second
    layers = [(1, names(frame))]
    for (start, stop), marks in (
        (LEVELS, splitting),
        (SHARES, share_dots),
        (ENERGY, energy_curves),
    ):
        if start < second < stop:
            layers.append((film.on_page(second, start, stop), marks(frame)))
    return layers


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
    film.command("heteronuclear", reel, __doc__)

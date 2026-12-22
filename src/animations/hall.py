"""Render the Hall effect reel: `python -m animations.hall [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import partial

import numpy as np

from animations import film, hall_sim
from animations import hall_view as view
from animations.film import (
    CARD,
    INK,
    NOTE,
    RED,
    SCENE_ENDS,
    axes,
    dashed,
    high,
    low,
    on_page,
)
from animations.marks import area, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

ELECTRONS = 4000
TAU = 1 / 1.5  # seconds of film between collisions
FLIGHT = 1.07  # length units between collisions
DRIFT = 0.35  # of the thermal speed
B = 0.62  # omega_c tau
B_ON = 5.6  # seconds of film
B_ON_CLOCK, CLOCK_END = 4, 24  # readings of the chart, in tau
SUBSTEPS = 4

PURPLE, LINE_BLUE = "#5C2487", "#1F4E9E"
BAR_RED, BAR_BLUE = "#AA4B3A", "#3E65AA"

FIELD_CHART = film.Frame()
METAL_CHART = film.Frame(left=225, right=945, top=1268, base=1732)
# Carriers per valence electron, (-1/ne) / R_H. Li, Na, Be, Mg and Al are in Table I
# of Ma, Zhao and Chen, Lat. Am. J. Phys. Educ. 3 (2009); the rest are the usual
# textbook values.
CARRIERS = {
    "Li": 0.8, "Na": 1.2, "K": 1.1, "Rb": 1.0, "Cs": 0.9,
    "Cu": 1.5, "Ag": 1.3, "Be": -0.2, "Mg": -0.4, "Al": -0.3,
}  # fmt: skip


def bold(
    words: str, size: float, note: str, y: float, note_y: float, note_size: float = 32,
    color: str = INK,
) -> str:  # fmt: skip
    """A sentence in place of a formula, with its note under it."""
    return level(y, size, color, f"*{words}*") + level(note_y, note_size, NOTE, note)


def words() -> list[tuple[float, float, str]]:
    """Everything still, as (start, stop, marks) in seconds."""
    field_end, metals_end = SCENE_ENDS
    alkali = " · ".join(f"{m} {comma(CARRIERS[m], 1)}" for m in ("Na", "K", "Rb", "Cs"))
    force = "bold(upright(F)) = -e (bold(upright(E)) + bold(upright(v)) times bold(upright(B)))"
    return [
        (0.66, 3.42, low(force, 66.5, "una corriente en $x$, un campo magnético en $z$", 1620, 1704)),
        (3.58, 6.09, bold("la fuerza de Lorentz tuerce a los electrones", 44.8,
                          "todos hacia el mismo borde de la placa", 1632, 1704)),
        (*CARD, level(942, 112, INK, "*El efecto Hall*")
         + level(1026, 65.7, RED, "contar los portadores con un imán")),
        (8.41, 11.82, low("abs(e cal(E)_H) = abs(e v_x B_z)", 66.5,
                          "los bordes se cargan hasta que el campo de Hall frena la desviación", 1620, 1704)),
        (12.95, field_end, field_axes()),
        (13.25, 16.08, high("cal(E)_H = v_x B", 46.3,
                            f"{ELECTRONS} electrones simulados uno a uno, con choques cada $tau$", 1124, 1197)),
        (16.18, 18.82, high("chevron.l v_y chevron.r -> 0", 48,
                            "en el estado estacionario no queda corriente transversal", 1124, 1197, 30.8)),
        (19.1, metals_end, metal_axes()),
        (19.83, 23.3, high("R_H = cal(E)_H / (j_x B_z) = -1 / (n e)", 46.5,
                           "midiendo $R_H$ se cuenta cuántos portadores hay por metro cúbico", 1091, 1207, 30.8)),
        (23.4, 29.82, bold("los alcalinos cumplen", 48.8,
                           f"portadores por electrón de valencia: #h(8pt) {alkali}", 1136, 1198, 30)),
        (30.42, 34.42, bold("Be, Mg, Al: #h(33pt) $bold(R_H > 0)$", 56,
                            "como si la corriente la llevaran cargas $+|e|$: los huecos", 1634, 1704, color=RED)),
        (35.6, np.inf, metal_axes()),
        (35.83, np.inf, bold("el signo de $bold(R_H)$ dice quién lleva la corriente", 45.3,
                             "electrones ($-|e|$) o huecos ($+|e|$): los huecos los explica la teoría de bandas",
                             1136, 1197, 30.2, RED)),
    ]  # fmt: skip


def title(second: float) -> str:
    """The name of the scene, which changes on the cut."""
    if second < 19:
        return "Nace el campo de Hall"
    if second < 30:
        return "$R_H = -1\\/n e$"
    return "El signo al revés"


def field_at(clock: np.ndarray | float, value: np.ndarray | float) -> np.ndarray:
    box = FIELD_CHART
    x = box.left + np.asarray(clock) / CLOCK_END * (box.right - box.left)
    y = box.base - (np.asarray(value) + 0.1) / 0.46 * (box.base - box.top)
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


def field_axes() -> str:
    box = FIELD_CHART
    xs = [(field_at(t, 0)[0], f"{t}") for t in range(0, 21, 5)]
    ys = [(field_at(0, v / 10)[1], comma(v / 10, 1)) for v in range(-1, 4)]
    on, limit = field_at(B_ON_CLOCK, DRIFT * B)
    level_line = np.array([(box.left, limit), (box.right, limit)])
    return (
        axes(xs, ys, "$bold(t\\/tau)$")
        + curve(np.array([(on, box.base), (on, box.top)]), "#6B4C86", 1.6, "(6pt, 6pt)")
        + level(1331, 27, PURPLE, "se enciende *B*", x=on + 9, align="left")
        + curve(level_line, "#B5574D", 1.6, "(8pt, 6pt)")
        + level(1398, 34, RED, "$bold(cal(E)_y)$ *(Hall)*", x=935, align="right")
        + level(1702, 34, LINE_BLUE, "$bold(chevron.l v_y chevron.r)$", x=935, align="right")
    )  # fmt: skip


def field_curves(second: float, run: hall_sim.Run) -> str:
    """Both averages up to now."""
    clock = (np.arange(len(run.hall_field)) / FPS - B_ON) / TAU + B_ON_CLOCK
    past = np.arange(len(clock)) <= round(second * FPS)
    done = past & (clock >= 0) & (clock <= CLOCK_END)
    return curve(field_at(clock[done], run.sideways[done]), LINE_BLUE, 2.4) + curve(
        field_at(clock[done], run.hall_field[done]), RED, 5.5
    )


def metal_x(i: int) -> float:
    return 267 + 70.7 * i


def metal_y(value: float) -> float:
    return 1616 - 193.5 * value


def metal_axes() -> str:
    box = METAL_CHART
    ys = [(metal_y(v / 10), comma(v / 10, 1)) for v in range(-5, 16, 5)]
    names = "".join(
        level(1763, 27, INK, f"*{metal}*", x=metal_x(i))
        + rule(metal_x(i), box.base, metal_x(i), box.base + 8, INK, 2)
        for i, metal in enumerate(CARRIERS)
    )
    return (
        axes([], ys, "", "$bold((-1\\/n e) \\/ R_H)$ medido", (135, 1500), box) + names
    )


def metal_bars(second: float) -> str:
    """Bars that rise one after another; the last scene fades those of electrons."""
    box = METAL_CHART
    last = second > 30
    marks = []
    for i, value in enumerate(CARRIERS.values()):
        grown = 1 if last else smooth((second - 19.9 - 0.35 * i) / 0.92)
        if not grown:
            continue
        x, pale = metal_x(i), last and value > 0
        top, bottom = metal_y(max(value * grown, 0)), metal_y(min(value * grown, 0))
        color = BAR_RED if value > 0 else BAR_BLUE
        corners = [(x - 22, top), (x + 22, top), (x + 22, bottom), (x - 22, bottom)]
        marks.append(area(np.array(corners), "#DFBEBB" if pale else color))
        y = metal_y(value * grown) + (-16 if value > 0 else 32)
        ink = faded("#C4C4C4" if pale else "#7A7A7A", grown)
        marks.append(level(y, 27, ink, comma(value, 1), x=x))
    zero, one = metal_y(0), metal_y(1)
    marks.append(rule(box.left, zero, box.right, zero, INK, 1.8))
    marks.append(dashed((box.left, one), (box.right, one)))
    marks.append(level(1405, 30, INK, "$R_H = -1\\/n e$", x=940, align="right"))
    return "".join(marks)


def moving(second: float, run: hall_sim.Run) -> list[tuple[float, str]]:
    """Marks that change with the frame, as (opacity, marks)."""
    field_end, metals_end = SCENE_ENDS
    parts = []
    if opacity := on_page(second, 12.95, field_end):
        parts.append((opacity, field_curves(second, run)))
    for start, stop in ((19.1, metals_end), (35.6, np.inf)):
        if opacity := on_page(second, start, stop):
            parts.append((opacity, metal_bars(second)))
    kind = "electrones" if second < view.SWAP else "huecos"
    y = view.camera(second).centre - 1.736 * 134.8
    y = np.interp(view.camera(second).scale, (67.7, 134.8), (480, y))
    name = level(y, 36.4, "#555555", f"*v de los {kind}*")
    parts.append((view.current_grown(second), name))
    if (grown := view.magnet_grown(second)) > 0.05:
        x, y = view.magnet_label(second)
        parts.append((1, level(y + 17 * grown, 50 * grown, PURPLE, "*B*", x=x)))
    return parts


def render(run: hall_sim.Run, frames: Sequence[int]) -> list[np.ndarray]:
    cues = words()
    images = []
    for frame in frames:
        second = frame / FPS
        recent = run.positions[max(frame - view.TRAIL_FRAMES, 0) : frame + 1]
        if second >= view.SWAP:
            recent = recent * [-1, 1, 1]
        scene = view.bar(second, recent, smooth((second - 5.5) / 2.1))
        marks = moving(second, run)
        images.append(film.compose(second, scene, title(second), cues, marks))
    return images


def carriers() -> hall_sim.Run:
    """The run read once per frame, with positions in the units of the scene."""
    dt = 1 / (FPS * SUBSTEPS * TAU)
    run = hall_sim.simulate(
        ELECTRONS,
        film.SECONDS * FPS * SUBSTEPS,
        dt=dt,
        drift=DRIFT,
        b=B,
        b_on_at=B_ON / TAU,
        half_bar=view.HALF_BAR / FLIGHT,
    )
    return hall_sim.Run(
        run.positions[::SUBSTEPS] * FLIGHT,
        run.hall_field[::SUBSTEPS],
        run.sideways[::SUBSTEPS],
    )


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(partial(render, carriers()), frames)


if __name__ == "__main__":
    film.command("hall", reel, __doc__)

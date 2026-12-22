"""Render the hysteresis reel: `python -m animations.hysteresis [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations import film
from animations.film import INK
from animations.hysteresis_sim import (
    DAMPING,
    FIELDS,
    HOLDS,
    SPIN,
    SWITCH,
    TILT,
    UNIAXIAL,
    WATCHED,
    coercivity,
    start,
)
from animations.lab_page import CHART, SOFT, Marks, arrow, caption, compose, titled
from animations.maghemite import CAMERA, VIEW, arrows, big, scale, small, spaced
from animations.maghemite_sim import BOLTZMANN
from animations.marks import circle, curve, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 24
LAST = SECONDS * FPS - 1
DATA = Path("media/hysteresis/hysteresis.npz")
GRID = "#C4C4C4"
SIZE = scale(LAST)

# Scenes are cut at these frames.
CARD, TORQUES, LOOP, END = 100, 170, 390, LAST + 100
RELAXES, SPIRAL, SWEEP = 227, 300, 403.5  # when each of them starts to move
OTHERS = 592


@lru_cache(maxsize=1)
def results() -> dict[str, np.ndarray]:
    with np.load(DATA) as data:
        return dict(data)


@lru_cache(maxsize=1)
def reversals() -> list[float]:
    return [coercivity(along) for along in results()["along"]]


def still_field() -> float:
    """The field of Stoner and Wohlfarth that turns the moment without haste."""
    parts = np.cos(TILT) ** (2 / 3) + np.sin(TILT) ** (2 / 3)
    return hard_field() * parts**-1.5


def hard_field() -> float:
    count, rest = moments()
    return 2 * UNIAXIAL * count / (rest * count * SPIN)


def moments() -> tuple[int, float]:
    """How many cations there are, and the moment of one on average."""
    kinds = results()["tetrahedral"]
    return len(kinds), float(1 - 2 * kinds.mean())


# The particle.


@lru_cache(maxsize=2)
def particle(index: int) -> np.ndarray:
    """The spins at one step of the sweep, or before it when `index` is -1."""
    data = results()
    way = 1 if index < len(FIELDS) else -1
    spins = -start() if index < 0 else way * data["spins"][index % len(FIELDS)]
    # Turned about the easy axis, which changes no energy, so that the field
    # leans to the right of the page.
    turn = np.array([CAMERA.view(axis)[0] for axis in np.eye(3)[:2]])
    x, y, z = spins.T
    spins = np.column_stack([x * turn[0] - y * turn[1], x * turn[1] + y * turn[0], z])
    return arrows(data["sites"], data["tetrahedral"], spins, SIZE, 1)


def index(frame: int) -> int:
    return int(np.clip(0.85 * (frame - SWEEP), 0, 2 * len(FIELDS) - 1))


def field(step: int) -> float:
    return float(FIELDS[step] if step < len(FIELDS) else -FIELDS[step - len(FIELDS)])


def picture(frame: int) -> tuple[np.ndarray, float] | None:
    if TORQUES <= frame < LOOP:
        return None
    if frame >= LOOP:
        return particle(index(frame)), 1
    dim = 1 - 0.62 * smooth((frame - 104) / 30)
    return particle(-1), dim * smooth((frame - 4) / 18)


TAIL = np.array([164, 818])


def pull(tesla: float) -> str:
    """The field, as an arrow at the left of the particle."""
    tip = TAIL + 56 * tesla * np.array([np.sin(TILT), -np.cos(TILT)])
    x, y = tip + ((27, -19) if tesla >= 0 else (23, 15))
    return arrow(TAIL, tip, INK, 3.4, 15) + level(y, 36, INK, "*H*", x=x)


def easy() -> str:
    line = curve(np.array([(164, 645), (164, 818)]), "#B5B5B5", 2, "(12pt, 8pt)")
    return line + level(622, 30, SOFT, "*eje fácil*", x=93)


def tilted() -> str:
    return pull(FIELDS[0]) + formula(864, 33, SOFT, "psi = 8 degree", x=164)


# The two torques on one spin, seen from 20 degrees above.

FOOT = np.array([506, 722])
LONG, OPEN, ABOVE = 227.8, np.radians(56.5), np.radians(20)
PHASE, DECAY = np.radians(-28), 0.043


def seen(opening, turn) -> np.ndarray:
    across, up = LONG * np.sin(opening), LONG * np.cos(opening) * np.cos(ABOVE)
    return FOOT + np.stack(
        [across * np.cos(turn), -up - across * np.sin(turn) * np.sin(ABOVE)], -1
    )


def around() -> str:
    return curve(seen(OPEN, np.linspace(0, 2 * np.pi, 120)), "#BDBDBD", 2)


def effective() -> str:
    tip = FOOT - (0, 270)
    return arrow(FOOT, tip, INK, 3.6, 15) + formula(
        435, 38, INK, 'upright(bold(H))_bold("ef")', x=548
    )


def spin() -> str:
    tip = seen(OPEN, PHASE)
    return arrow(FOOT, tip, INK, 3.6, 15) + level(672, 38, INK, "*S*", x=702)


def turning() -> str:
    tip = seen(OPEN, PHASE)
    return arrow(tip, tip + (76, -66), INK, 3.2, 14) + level(
        577, 32, INK, "*precesión*", x=843
    )


def damping() -> str:
    tip = seen(OPEN, PHASE)
    name = level(541, 32, SOFT, "*amortiguamiento*", x=224)
    return (
        rule(368, 534, 646, 596, "#CFCFCF", 1.6)
        + arrow(tip, tip + (-46, -74), "#5A5A5A", 3, 13)
        + name
    )


def spiral(frame: int) -> str:
    turn = np.linspace(0, 2 * np.pi * (frame - SPIRAL + 1) / 17, 40 + 6 * frame)
    opening = 2 * np.arctan(np.tan(OPEN / 2) * np.exp(-DECAY * turn))
    return curve(seen(opening, PHASE + turn), "#8E8E8E", 2.2)


# Words.


def title() -> str:
    first, last = reversals()[0], reversals()[-1]
    return titled(
        f"$gamma$-Fe#sub[2]O#sub[3] de 4,0 nm: $mu_0 H_c$ va de "
        f"{comma(first, 2)} a {comma(last, 2)} T según la prisa",
        37,
    )


def shape() -> str:
    count, _ = moments()
    return spaced("octaedro truncado", "$bold(D) =$ 4,0 nm", f"{count} cationes")


def kinds() -> str:
    a = int(results()["tetrahedral"].sum())
    count, rest = moments()
    return spaced(
        f'{a} Fe$bold(""_A)$ arriba',
        f'{count - a} Fe$bold(""_B)$ abajo',
        f"$bold(m_0) =$ {comma(rest, 3)}",
    )


def barrier() -> str:
    joules = UNIAXIAL * moments()[0]
    return big("E(theta) = k_u N sin^2 theta") + small(
        f"$Delta E = k_u N =$ {comma(joules * 1e20, 2)} $dot 10^(-20)$ J "
        f"$= {joules / BOLTZMANN:.0f} thin k_B$ K"
    )


def anisotropy() -> str:
    value = comma(hard_field(), 2)
    return big(f'mu_0 H_K = (2 k_u N) / mu_"neto" = "{value}" thin upright(T)') + small(
        '$mu_"neto" = m_0 N mu_s, quad psi = 8 degree$'
    )


def method() -> str:
    return level(566, 39.5, INK, "*DINÁMICA DE ESPÍN ATOMÍSTICA*")


def after() -> str:
    text = "*Landau-Lifshitz-Gilbert #h(14pt) · #h(14pt) integrador de Heun*"
    return level(647, 33.5, SOFT, text)


def torques() -> str:
    drawn = comma(DECAY, 2)
    return caption(f"los dos pares de la LLG #h(24pt) (dibujo: $alpha =$ {drawn})")


def motion() -> str:
    pulled = 'upright(bold(S)) times upright(bold(H))_"ef"'
    return formula(
        1062,
        39,
        INK,
        f"(upright(d) upright(bold(S))) / (upright(d) t) = -gamma / (1 + alpha^2) "
        f"[{pulled} + alpha thin upright(bold(S)) times ({pulled})]",
    ) + small(
        f'$gamma = "1,76" dot 10^11$ s$""^(-1)$T$""^(-1), quad alpha = {DAMPING:.0f}$'
    )


def pulls() -> str:
    body = 'upright(bold(H))_"ef" = -1 / mu_s thin (partial cal(H)) / (partial upright(bold(S))) '
    return big(body) + small("canje + anisotropía + Zeeman")


def heun() -> str:
    guess, now = "tilde(upright(bold(S)))", "upright(bold(S))_n"
    return big(f"{guess} = {now} + Delta t thin upright(bold(f))({now})", 43) + formula(
        1187,
        30.5,
        INK,
        f"upright(bold(S))_(n+1) = {now} + (Delta t) / 2 "
        f'[upright(bold(f))({now}) + upright(bold(f))({guess})], quad Delta t = 1 "fs"',
    )


def along() -> str:
    return big("m_parallel = |m| thin (hat(m) dot hat(h))") + small(
        f"{2 * len(FIELDS)} campos × {HOLDS[-1]} ps por escalón"
    )


def verdict() -> str:
    value = comma(reversals()[-1], 2)
    return big(
        f'mu_0 H_c = "{value}" thin upright(T) "a" {HOLDS[-1]} "ps"', 50
    ) + small(f"estático (Stoner-Wohlfarth): {comma(still_field(), 2)} T")


def strength(frame: int) -> str:
    tesla = field(index(frame))
    sign = "−" if tesla < 0 else ""
    return caption(f"$bold(mu_0 H) =$ {sign}{comma(abs(tesla), 2)} T") + pull(tesla)


# Charts.


def hill(degrees):
    turn = np.asarray(degrees, float)
    return np.stack(
        [182 + 731 / 360 * turn, 1566 - 239 * np.sin(np.radians(turn)) ** 2], -1
    )


def slopes() -> str:
    xs = [(float(hill(d)[0]), f"*{d}*") for d in range(0, 361, 90)]
    ys = [(1566 - 239 * v, f"*{name}*") for v, name in ((0, "0"), (0.5, "0,5"), (1, 1))]
    name = '$bold(theta) thick bold("(grados)")$'
    axes = film.axes(
        xs, ys, name, "$bold(E \\/ Delta E)$", (57, 1428), CHART, 30, 30, 38
    )
    return axes + curve(hill(np.linspace(0, 360, 200)), INK, 3.8)


def climb() -> str:
    x, top = hill(90)
    middle, reach = np.array([x, (top + 1566) / 2]), (0, 117)
    return (
        arrow(middle, middle + reach, INK, 2.4, 10)
        + arrow(middle, middle - reach, INK, 2.4, 10)
        + formula(1447, 35, INK, "bold(Delta E = k_u N)", x=489)
    )


def when(picoseconds):
    return 175 + 744 / WATCHED * np.asarray(picoseconds, float)


def upright(value):
    return 1428 - 136 * np.asarray(value, float)


def clock() -> str:
    xs = [(float(when(t)), f"*{t}*") for t in range(0, WATCHED + 1, 20)]
    ys = [(float(upright(v)), f"*{'−' if v < 0 else ''}{abs(v)}*") for v in (-1, 0, 1)]
    name = '$bold(t) thick bold("(ps)")$'
    zero = rule(CHART.left, 1428, CHART.right, 1428, GRID, 2)
    return zero + film.axes(xs, ys, name, "$bold(m_z)$", (68, 1428), CHART, 30, 30, 38)


def against() -> str:
    return level(1328, 30, SOFT, f"*$bold(mu_0 H) =$ {SWITCH:.0f} T*", x=838)


def relaxing(frame: int) -> str:
    moment = results()["reversal"]
    shown = int(np.clip((frame - RELAXES) / 150, 0, 1) * (len(moment) - 1)) + 1
    if shown < 2:
        return ""
    times = when(np.arange(shown) / 10)
    return curve(np.column_stack([times, upright(moment[:shown])]), INK, 3.8)


def crossing() -> str:
    moment = results()["reversal"]
    after = int(np.flatnonzero(moment > 0)[0])
    time = (after - moment[after] / (moment[after] - moment[after - 1])) / 10
    x = float(when(time))
    line = curve(np.array([(x, 1276), (x, 1581)]), INK, 2.2, "(9pt, 6pt)")
    return line + level(1540, 33, INK, f"*{comma(time, 1)} ps*", x=x + 21, align="left")


def across(tesla):
    return 547.5 + 124.2 * np.asarray(tesla, float)


def moment(value):
    return 1428 - 332 * np.asarray(value, float)


def plane() -> str:
    signs = ((-1, "−"), (0, ""), (1, ""))
    names = {-3: "−3", -1.5: "−1,5", 0: "0", 1.5: "1,5", 3: "3"}
    xs = [(float(across(v)), f"*{name}*") for v, name in names.items()]
    ys = [
        (float(moment(0.4 * way)), f"*{sign}{'0,4' if way else '0'}*")
        for way, sign in signs
    ]
    grid = rule(CHART.left, 1428, CHART.right, 1428, GRID, 2) + rule(
        547.5, CHART.top, 547.5, CHART.base, GRID, 2
    )
    name = '$bold(mu_0 H) thick bold("(T)")$'
    return grid + film.axes(
        xs, ys, name, "$bold(m_parallel)$", (40, 1428), CHART, 30, 30, 38
    )


def branches(which: int) -> np.ndarray:
    """The whole loop at one hold, there and back."""
    down = np.column_stack([across(FIELDS), moment(results()["along"][which])])
    middle = (float(across(0)), float(moment(0)))
    return np.concatenate([down, 2 * np.array(middle) - down])


def dot(at) -> str:
    return circle(np.asarray(at, float), 8.4, f'fill: rgb("{INK}")')


def loop(frame: int) -> str:
    points = branches(-1)[: index(frame) + 1]
    line = curve(points, INK, 4) if len(points) > 1 else ""
    return line + dot(points[-1])


def turned() -> str:
    x = float(across(-reversals()[-1]))
    name = formula(1397, 40, INK, "bold(H_c)", x=x + 43)
    return dot((x, 1428)) + name


def opposite() -> str:
    return dot((float(across(reversals()[-1])), 1428))


def others() -> str:
    lines = [curve(branches(which), "#8C8C8C", 2) for which in range(len(HOLDS) - 1)]
    names = []
    for which, hold in enumerate(HOLDS):
        y = 1348 + 39 * which
        points = branches(which)[: len(FIELDS)]
        x = np.interp(y - 10, points[:, 1], points[:, 0]) - 12
        color = INK if hold == HOLDS[-1] else SOFT
        names.append(level(y, 28, color, f"*{hold} ps*", x=float(x), align="right"))
    return "".join(lines + names)


def cues(frame: int) -> list[tuple[int, int, int, Marks]]:
    """Stills as (start, stop, frames to come, marks), for the scene of `frame`."""
    first = [
        (0, 44, 18, shape),
        (44, CARD, 5, kinds),
        (2, 47, 13, barrier),
        (51, 99, 13, anisotropy),
        (1, TORQUES, 18, slopes),
        (30, TORQUES, 18, climb),
        (34, CARD, 17, easy),
        (57, CARD, 24, tilted),
        (105, TORQUES, 16, method),
        (118, TORQUES, 16, after),
    ]
    second = [
        (0, LOOP, 1, torques),
        (0, LOOP, 1, clock),
        (172, LOOP, 16, effective),
        (176, 245, 9, motion),
        (190, LOOP, 14, spin),
        (212, LOOP, 18, around),
        (234, LOOP, 16, turning),
        (RELAXES, LOOP, 14, against),
        (249, 317, 13, pulls),
        (268, LOOP, 28, damping),
        (312, LOOP, 26, crossing),
        (320, 389, 13, heun),
    ]
    passed = int(SWEEP + (3 + reversals()[-1]) / 0.05 / 0.85) + 1
    third = [
        (0, END, 1, plane),
        (397, 537, 12, along),
        (passed, END, 8, turned),
        (549, END, 14, verdict),
        (549, END, 14, opposite),
        (OTHERS, END, 34, others),
    ]
    scene = first if frame < TORQUES else second if frame < LOOP else third
    return [(0, END, 20, title), *scene]


def moving(frame: int) -> list:
    if frame >= LOOP:
        return [(0, END, strength), (0, END, loop)]
    return [(SPIRAL, LOOP, spiral), (RELAXES, LOOP, relaxing)]


def page(frame: int) -> np.ndarray:
    return compose(frame, LAST, picture(frame), VIEW, cues(frame), moving(frame))


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [page(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("hysteresis", reel, __doc__, SECONDS)

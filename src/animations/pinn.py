"""Render the physics-informed network reel: `python -m animations.pinn [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, film, typeset
from animations.film import BLUE, INK, NOTE, RED, Frame, decimal
from animations.marks import area, circle, curve, rule, smooth
from animations.palette import comma
from animations.pinn_training import (
    CHECKS,
    DATA,
    EPOCHS,
    KEPT,
    MEASURED,
    MEASUREMENTS,
    SPAN,
    START,
    STIFFNESS,
    WEIGHT,
    error,
    exact,
    measurements,
)  # fmt: skip
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 30
LAST = SECONDS * FPS - 1
SHOTS = Path("media/pinn-shots")
PALE, FAINT, TRUTH = "#808080", "#949494", "#B9B9B9"
LEAVES = 9  # frames

# Scenes end at these frames.
OPENING, PENDULUM, FITTED, END = 149, 360, 630, LAST + 100
# Top, left and side of the picture, across the page and in its box.
PAGE, BOX = np.array([270, 0, 1080]), np.array([165, 195, 690])
SHRINKS = (149, 184)
SWEEP = (205, 300)

SWING = Frame(158, 929, 1088, 1440)
FIT = Frame(158, 929, 900, 1350)
ROWS = np.linspace(240, 555, 6)
COLUMNS = (337, 488, 637)
TIME, ANGLE = (149, 397), (810, 397)
SPACE = "#h(0.15em)"
DOT = f"{SPACE}·{SPACE}"


def place(t: np.ndarray, angle: np.ndarray, frame: Frame) -> np.ndarray:
    x = frame.left + (frame.right - frame.left) * np.asarray(t) / SPAN
    y = frame.base - (frame.base - frame.top) * (np.asarray(angle) + 2) / 4.2
    return np.column_stack([x, y])


def chart(frame: Frame) -> str:
    """Axes, with the measured seconds shaded."""
    corners = np.array([(0, -2), (MEASURED, -2), (MEASURED, 2.2), (0, 2.2)])
    xs = [(place([n], [0], frame)[0, 0], str(n)) for n in range(7)]
    ys = [(place([0], [n], frame)[0, 1], f"${n}$") for n in range(-2, 3)]
    middle = (frame.top + frame.base) / 2
    return (
        area(place(*corners.T, frame), "#EDEDED")
        + film.axes(xs, ys, "", "$bold(theta)$ (rad)", (87, middle), frame, 28, 28, 36)
        + level(frame.base + 67, 31.5, INK, "*$bold(t)$ (s)*", x=543)
    )


def key(x: float, y: float, text: str, mark: str) -> str:
    return mark + level(y, 26.5, INK, text, x=x, align="left")


def swing_chart() -> str:
    dashes = curve(np.array([(454, 1405), (500, 1405)]), "#555555", 3, "(9pt, 5pt)")
    return (
        chart(SWING)
        + key(240, 1413, "solución exacta", rule(176, 1405, 226, 1405, TRUTH, 7))
        + key(518, 1413, "aproximación $sin theta approx theta$", dashes)
    )


def swing(frame: int) -> str:
    """The exact pendulum and the small-angle one, up to the same second."""
    start, stop = SWEEP
    now = SPAN * smooth((frame - start) / (stop - start))
    if not now:
        return ""
    t = np.linspace(0, now, max(2, int(60 * now)))
    small = START * np.cos(np.sqrt(STIFFNESS) * t)
    return curve(place(t, exact(t), SWING), TRUTH, 7) + (
        curve(place(t, small, SWING), "#555555", 3, "(9pt, 5pt)")
    )


def fit_chart(name: str, color: str) -> str:
    t = np.linspace(0, SPAN, 361)
    return (
        chart(FIT)
        + level(922, 26, FAINT, "medido", x=260)
        + curve(place(t, exact(t), FIT), TRUTH, 7)
        + key(240, 1288, "solución exacta", rule(176, 1280, 226, 1280, TRUTH, 7))
        + key(518, 1288, "mediciones", circle((478, 1280), 6.5, f'fill: rgb("{INK}")'))
        + key(240, 1323, name, rule(176, 1316, 225, 1316, color, 3.5))
    )


def points() -> str:
    places = place(*measurements(), FIT)
    return "".join(circle(at, 6.5, f'fill: rgb("{INK}")') for at in places)


@lru_cache(maxsize=1)
def training() -> dict[str, np.ndarray]:
    with np.load(DATA) as data:
        return dict(data)


def fitted(name: str, color: str, start: int, stop: int, frame: int) -> str:
    """The network's curve while it trains, and the epoch it has reached."""
    epoch = EPOCHS * smooth((frame - start) / (stop - start)) ** 2
    curves = training()[name]
    before = min(int(epoch / KEPT), len(curves) - 2)
    share = epoch / KEPT - before
    angle = (1 - share) * curves[before] + share * curves[before + 1]
    count = f"{KEPT * round(epoch / KEPT):,}".replace(",", "#h(0.17em)")
    return film.clipped(
        place(training()["t"], angle, FIT), FIT, color, 3.5
    ) + level(892, 32, FAINT, f"época {count}", x=929, align="right")  # fmt: skip


def gap(name: str, color: str, start: int, stop: int, frame: int) -> str:
    """The distance from the trained network to the pendulum, past the data."""
    share = np.clip((frame - start) / (stop - start), 0, 1)
    now = MEASURED + (SPAN - MEASURED) * share
    angle = np.interp(now, training()["t"], training()[name][-1])
    truth, guess = place([now, now], [exact(np.array([now]))[0], angle], FIT)
    return (
        rule(*truth, *guess, INK, 2.5)
        + circle(truth, 8, f'fill: rgb("{PALE}")')
        + circle(guess, 8, f'fill: rgb("{color}")')
    )


def network(color: str) -> str:
    layers = [[TIME], *([(x, y) for y in ROWS] for x in COLUMNS), [ANGLE]]
    links = "".join(
        rule(*a, *b, "#CECECE", 1)
        for i in range(len(layers) - 1)
        for a, b in product(layers[i], layers[i + 1])
    )
    neurons = "".join(
        circle(at, 8, f'fill: rgb("{color}")') for layer in layers[1:4] for at in layer
    )
    ends = "".join(circle(at, 10, f'fill: rgb("{INK}")') for at in (TIME, ANGLE))
    more = "".join(level(604, 20, NOTE, "$dots.v$", x=x) for x in COLUMNS)
    names = level(458, 43, INK, "$t$", x=149)
    names += level(461, 40, INK, '$theta_"red" (t)$', x=810)
    title = level(191, 31.4, PALE, "3 capas ocultas de 48 neuronas (tanh)", x=528)
    return links + neurons + ends + more + names + title


def derivatives() -> str:
    """The arrow from the network's angle to its time derivatives."""
    start, stop = np.array([830, 372]), np.array([899, 280])
    along = (stop - start) / np.linalg.norm(stop - start)
    across = np.array([-along[1], along[0]])
    head = [stop, stop - 15 * along + 6 * across, stop - 15 * along - 6 * across]
    return (
        rule(*start, *(stop - 12 * along), RED, 2.8)
        + area(np.array(head), RED)
        + level(267, 41, RED, "$dot(theta), space dot.double(theta)$", 907, "left")
        + level(319, 25.5, PALE, "diferenciación", 907, "left")
        + level(345, 25.5, PALE, "automática", 907, "left")
    )


def missed(name: str, digits: int) -> str:
    miss = error(training()["t"], training()[name][-1])
    return f"{comma(miss, digits)} rad"


def data_miss() -> str:
    text = f"pero fuera de ellos se equivoca: error = {missed('data', 2)}"
    return level(1526, 38.1, INK, text)


def both_misses() -> str:
    text = f"error para $t > {decimal(MEASURED, 1)}$ s: red {missed('data', 2)}"
    return level(1526, 38.1, INK, f"{text} {DOT} PINN {missed('physics', 3)}")


DATA_LOSS = (
    'cal(L)_"datos" = 1/N scripts(script(sum))_(i=1)^N (theta_"red" (t_i) - theta_i)^2'
)
FULL_LOSS = (
    'cal(L) = cal(L)_"datos" + w lr(chevron.l r(t)^2 chevron.r) + dot(theta)(0)^2'
)
DEGREES = round(np.degrees(START))

# (start, stop, frames to come, marks)
CUES = (
    (21, OPENING, 12, lambda: level(1451, 46, INK, "*Redes neuronales informadas por la física*")),
    (21, OPENING, 10, lambda: level(1519, 41.6, RED, "la ecuación de movimiento como parte del entrenamiento")),
    (37, OPENING, 10, lambda: level(1581, 31.4, FAINT, "Raissi, Perdikaris y Karniadakis, J. Comput. Phys. 378, 686 (2019)")),
    (153, PENDULUM, 9, lambda: level(81, 52.2, INK, "El péndulo no lineal")),
    (176, PENDULUM, 9, lambda: formula(936, 56, RED, "dot.double(theta) + g/L sin theta = 0")),
    (186, PENDULUM, 9, lambda: level(1018, 31, NOTE, f"$theta$: ángulo con la vertical {DOT} $g\\/L = {decimal(STIFFNESS, 2)} thin upright(s)^(-2)$ ($L = 1$ m) {DOT} $theta_0 = 1$ rad $approx {DEGREES}°$")),
    (201, PENDULUM, 10, swing_chart),
    (291, PENDULUM, 10, lambda: level(1580, 38, INK, f"con ${DEGREES}°$ la aproximación de ángulo pequeño se desfasa:")),
    (299, PENDULUM, 10, lambda: level(1620, 38, INK, "hay que resolver la ecuación no lineal completa")),
    (363, FITTED, 9, lambda: level(81, 52.2, INK, "Red entrenada solo con datos")),
    (366, FITTED, 9, partial(network, BLUE)),
    (376, FITTED, 9, lambda: formula(728, 48, RED, DATA_LOSS)),
    (386, FITTED, 9, lambda: level(810, 28.8, NOTE, f"pérdida: error cuadrático medio en los $N = {MEASUREMENTS}$ puntos medidos ($t <= {decimal(MEASURED, 1)}$ s)")),
    (391, FITTED, 10, partial(fit_chart, "red", BLUE)),
    (421, FITTED, 10, lambda: level(1588, 22.9, FAINT, f"época: una pasada completa del entrenamiento {DOT} error: raíz del error cuadrático medio para $t > {decimal(MEASURED, 1)}$ s")),
    (521, FITTED, 10, lambda: level(1481, 38.1, INK, "la red ajusta los puntos medidos,")),
    (531, FITTED, 10, data_miss),
    (633, END, 9, lambda: level(81, 52.2, INK, "Red informada por la física (PINN)")),
    (636, END, 9, partial(network, RED)),
    (636, END, 10, derivatives),
    (646, END, 9, lambda: formula(711, 46.4, RED, FULL_LOSS)),
    (651, END, 10, lambda: formula(775, 41.3, RED, "r = dot.double(theta) + inline(g/L) sin theta")),
    (656, END, 9, lambda: level(835, 25.8, NOTE, f"$r$: residuo de la ecuación, evaluado en {CHECKS} tiempos de $[0, {SPAN:.0f}]$ s, también donde no hay datos")),
    (661, END, 10, partial(fit_chart, "PINN", RED)),
    (821, END, 10, lambda: level(1481, 38.1, INK, "la ecuación guía a la red donde no hay mediciones")),
    (831, END, 10, both_misses),
    (692, END, 8, lambda: level(1588, 28.3, FAINT, f"misma red, mismos datos y mismo optimizador (Adam) {DOT} $w = {decimal(WEIGHT, 2)}$")),
)  # fmt: skip

# (start, stop, marks of the frame, marks over them)
MOVING = (
    (201, PENDULUM, swing, None),
    (391, FITTED, partial(fitted, "data", BLUE, 400, 560), points),
    (550, FITTED, partial(gap, "data", BLUE, 550, FITTED - LEAVES), None),
    (661, END, partial(fitted, "physics", RED, 670, 860), points),
    (850, END, partial(gap, "physics", RED, 850, LAST), None),
)


def shot(page: np.ndarray, frame: int) -> None:
    """The pendulum, wide in the first scene, then shrinking into its box."""
    if frame >= PENDULUM:
        return
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        start, stop = SHRINKS
        place = PAGE + smooth((frame - start) / (stop - start)) * (BOX - PAGE)
        top, left, side = (int(n) for n in np.rint(place))
        if side != image.width:
            image = image.resize((side, side), Image.Resampling.LANCZOS)
        picture = np.asarray(image.convert("RGB"), float)
    seen = smooth(min((frame + 2) / 10, (PENDULUM - frame) / LEAVES))
    box = page[top : top + side, left : left + side]
    box += seen * (picture - box)


def paint(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    shot(page, frame)
    for start, stop, ramp, marks in CUES:
        if opacity := smooth(min((frame - start + 1) / ramp, (stop - frame) / LEAVES)):
            typeset.stamp(page, still(marks), opacity)
    for start, stop, marks, over in MOVING:
        opacity = smooth(min((frame - start + 1) / 10, (stop - frame) / LEAVES))
        if opacity and (moving := marks(frame)):
            typeset.stamp(page, typeset.layer(moving), opacity)
        if opacity and over:
            typeset.stamp(page, still(over), opacity)
    page += (1 - smooth((LAST - frame) / 18)) * (canvas.PAPER - page)
    return np.rint(page).astype(np.uint8)


@lru_cache(maxsize=16)
def still(marks) -> np.ndarray:
    return typeset.layer(marks())


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("pinn", reel, __doc__, SECONDS)

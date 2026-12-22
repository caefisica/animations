"""Render the wave packet reel: `python -m animations.packet [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import partial

import numpy as np

from animations import canvas, film, palette, typeset
from animations import packet_sim as sim
from animations.film import GREY, INK, NOTE
from animations.marks import circle, curve, faded, rule, smooth
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 42
LAST = SECONDS * FPS - 1
SCALE = 1.5
FAINT = "#A6A6A6"

# Scenes start at these frames. Lengths are in units of SCALE page pixels.
ADDING, MOVING, RIDING, SPREADING, AIRY = 195, 450, 690, 900, 1080
WIDE = np.arange(490.0)
MIDDLE = 244.5
LINES = 36
BACK, FRONT = (142, 258), (79, 483)
PEAK = 73
EARLY = 0.08  # of the final time, already gone when a scene starts

CARRIER = 2 * np.pi / 6.95
STEP = CARRIER / 70
DRIFT = 0.055  # radians a frame, so that the sum never stands still
ADDED = {
    0.5: 195, -0.5: 234, 1.5: 249, -1.5: 260, -2.5: 270, 2.5: 278, 3.5: 286,
    -3.5: 294, 4.5: 301, -4.5: 308, -5.5: 315, 5.5: 324, -6.5: 335, 6.5: 345,
    7.5: 355, -7.5: 366, 8.5: 377, -8.5: 387, -9.5: 398, 9.5: 408,
}  # fmt: skip
ARRIVES, LEAVES = 5, 7  # frames

AIRY_UNIT, AIRY_START, AIRY_END = 23.3, 205, 6.3
AIRY_PEAK = 0.53566

BASE = 1053.5  # of the charts
OMEGA_AT, OMEGA_K, OMEGA_UP = 121, 320, 78
TAU_AT, TAU, WIDTH_UP = 123.5, 154.3, 53
SHIFT_AT, SHIFT_T = 123, 72.8


def page(points: np.ndarray | Sequence) -> np.ndarray:
    return np.asarray(points, float) * SCALE


def line(points: Sequence, color: str, width: float, *dash: str) -> str:
    return curve(page(points), color, width, *dash)


def words(x: float, y: float, size: float, color: str, text: str) -> str:
    return level(y * SCALE, size, color, text, x=x * SCALE)


def maths(y: float, text: str, size: float = 53) -> str:
    return formula(y * SCALE, size, INK, text)


def arrow(tail: Sequence[float], head: Sequence[float], color: str = INK) -> str:
    tail, head = page(tail), page(head)
    along = (head - tail) / np.linalg.norm(head - tail)
    across = np.array([-along[1], along[0]])
    barbs = [head - 13 * along + side * 7 * across for side in (1, -1)]
    return curve(np.array([tail, head]), color, 2) + curve(
        np.array([barbs[0], head, barbs[1]]), color, 2
    )


def clock(frame: int, start: int, stop: int) -> float:
    """The part of a scene's time that has gone, from EARLY to one."""
    return EARLY + (1 - EARLY) * smooth((frame - start) / (stop - 1 - start))


def flat(frame: int) -> str:
    if frame < ADDING:
        crest = 0.52 + 0.2355 * (frame - 60)
        wave = np.cos(2 * np.pi / 48.05 * (79 + WIDE - crest))
    else:
        weights = np.array(
            [smooth((frame - at + 1) / ARRIVES) for at in ADDED.values()]
        )
        weights[0] = 1
        waves = CARRIER + STEP * np.array(list(ADDED))
        fine = np.arange(0, 489.01, 0.5)
        wave = sim.superposition(fine - MIDDLE, waves, weights)
        wave = (wave * np.exp(-1j * DRIFT * (frame - ADDING))).real
        return line(np.column_stack([79 + fine, 434.5 - 146.5 * wave]), INK, 2.2)
    return line(np.column_stack([79 + WIDE, 434.5 - 146.5 * wave]), INK, 2.6)


def profiles(frame: int) -> np.ndarray:
    """The height of the wave along each line, from time zero to now."""
    if frame < RIDING:
        now = 0.592 * clock(frame, MOVING, RIDING)
        packet = partial(sim.gaussian, WIDE - 70, 22.8, 2 * np.pi / 10.99)
    elif frame < SPREADING:
        now = 0.106 * clock(frame, RIDING, SPREADING)
        packet = partial(sim.comoving, WIDE - MIDDLE, 61.2, 2 * np.pi / 29.57)
    elif frame < AIRY:
        now = tau_now(frame)
        packet = partial(sim.comoving, WIDE - MIDDLE, 17.8, 2 * np.pi / 8.55)
    else:
        times = np.linspace(0, airy_now(frame), LINES)
        z = (WIDE - AIRY_START) / AIRY_UNIT
        return np.array([np.abs(sim.airy_packet(z, t)) for t in times]) / AIRY_PEAK
    return np.array([packet(t).real for t in np.linspace(0, now, LINES)])


def tau_now(frame: int) -> float:
    return 3 * clock(frame, SPREADING, AIRY)


def airy_now(frame: int) -> float:
    return AIRY_END * clock(frame, AIRY, LAST - 16)


def waterfall(frame: int) -> str:
    marks = []
    for index, heights in enumerate(profiles(frame)):
        near = index / (LINES - 1)
        x0, y0 = np.array(BACK) + near * (np.array(FRONT) - BACK)
        points = page(np.column_stack([x0 + WIDE, y0 - PEAK * heights]))
        steps = "".join(f"curve.line(({x:.1f}pt,{y:.1f}pt))," for x, y in points)
        x, y = points[0]
        left, right, floor = x, points[-1, 0], (y0 + PEAK + 2) * SCALE
        grey = round(0x50 - 0x38 * near)
        marks.append(
            f"#place(top + left, curve(fill: paper, curve.move(({left:.1f}pt,{floor:.1f}pt)),"
            f"{steps}curve.line(({right:.1f}pt,{floor:.1f}pt))))\n"
            f"#place(top + left, curve(stroke: (paint: luma({grey}), join: "
            f'"round", thickness: {0.8 + 0.8 * near:.2f}pt), '
            f"curve.move(({x:.1f}pt,{y:.1f}pt)),{steps}))\n"
        )
    return f'#let paper = rgb("{palette.PAPER}")\n' + "".join(marks)


def flat_axes() -> str:
    return (
        arrow((39.5, 434), (39.5, 308))
        + arrow((39.5, 434), (229, 434))
        + words(27, 297, 38, INK, "$Psi$")
        + words(243, 440, 38, INK, "$x$")
    )


def deep_axes(name: str) -> str:
    return (
        arrow((39.5, 566.5), (39.5, 440))
        + arrow((39.5, 566.5), (229, 566.5))
        + arrow((663, 260), (601, 482))
        + words(28, 428, 38, INK, name)
        + words(243, 572, 38, INK, "$x$")
        + words(588, 505, 38, INK, "$t$")
    )


def base_axis() -> str:
    return line([(105, BASE), (625, BASE)], INK, 2)


def ticks(marks: Sequence[tuple[float, str]]) -> str:
    return "".join(
        line([(x, BASE), (x, BASE + 7)], INK, 2) + words(x, 1076, 28, INK, text)
        for x, text in marks
    )


def omega_x(k: np.ndarray | float) -> np.ndarray | float:
    return OMEGA_AT + OMEGA_K * k


def omega_chart() -> str:
    k = np.linspace(0, 1.5, 80)
    return (
        base_axis()
        + ticks([(omega_x(0), "$0$"), (omega_x(1), "$k_0$")])
        + "".join(
            line([(omega_x(k), BASE), (omega_x(k), BASE + 7)], INK, 2)
            for k in (0.5, 1.5)
        )
        + line(np.column_stack([omega_x(k), BASE - OMEGA_UP * k**2]), INK, 3)
        + circle(page((omega_x(1), BASE - OMEGA_UP)), 6.5, f'fill: rgb("{INK}")')
        + words(118, 872, 38, INK, "$omega$")
        + words(365, 1100, 32, INK, "$k$")
    )


def group_line() -> str:
    return line(
        [(omega_x(0.5), BASE), (omega_x(1.5), BASE - 2 * OMEGA_UP)],
        INK, 2, "(9pt, 6pt)",
    ) + words(627, 902, 34, INK, "$v_upright(g)$")  # fmt: skip


def phase_line() -> str:
    return line(
        [(omega_x(0), BASE), (omega_x(1.5), BASE - 1.5 * OMEGA_UP)],
        GREY, 2.4, '(2pt, 6pt)',
    ) + words(627, 942, 34, GREY, "$v_upright(f)$")  # fmt: skip


def half_dot() -> str:
    style = f'fill: white, stroke: 2pt + rgb("{INK}")'
    at = omega_x(0.5)
    return circle(page((at, BASE)), 7, style) + words(at, 1076, 28, INK, "$k_0\\/2$")


def spectrum_x(offset: float) -> float:
    return 365 + 14.42 * offset


def spectrum_axes() -> str:
    ends = [spectrum_x(side * 9.5) for side in (-1, 1)]
    return (
        base_axis()
        + ticks([(365, "$k_0$")])
        + "".join(line([(x, BASE), (x, BASE + 7)], INK, 2) for x in ends)
        + words(129, 872, 38, INK, "$g(k)$")
        + words(365, 1100, 32, INK, "$k$")
    )


def spectrum_width() -> str:
    left, right = spectrum_x(-9.5), spectrum_x(9.5)
    return (
        arrow((365, 900), (left, 900), GREY)
        + arrow((365, 900), (right, 900), GREY)
        + words(365, 887, 34, GREY, "$Delta k$")
    )


def bars(frame: int) -> str:
    gone = 1 - smooth((frame - 432) / 7)
    return "".join(
        line([(spectrum_x(offset), BASE), (spectrum_x(offset), 928)],
             faded(INK, gone * smooth((frame - at + 1) / ARRIVES)), 4)
        for offset, at in ADDED.items() if frame >= at
    )  # fmt: skip


def tau_chart() -> str:
    names = ("$0$", "$tau$", "$2 tau$", "$3 tau$")
    return (
        base_axis()
        + ticks([(TAU_AT + TAU * n, name) for n, name in enumerate(names)])
        + words(125, 870, 38, INK, "$Delta x$")
        + words(365, 1100, 32, INK, "$t$")
    )


def tau_curve(start: float, stop: float) -> np.ndarray:
    t = np.linspace(start, stop, 80)
    return np.column_stack([TAU_AT + TAU * t, BASE - WIDTH_UP * sim.spread(t)])


def tau_bound() -> str:
    t = np.linspace(0, 3, 160) ** 2 / 3
    bound = BASE - WIDTH_UP * np.sqrt(2 * t)
    return line(
        np.column_stack([TAU_AT + TAU * t, bound]), GREY, 2.4, "(2pt, 6pt)"
    ) + words(565, 956, 32, GREY, "$sqrt(planck t \\/ m)$")


def shift_height(time: np.ndarray | float) -> np.ndarray | float:
    return BASE - 176.5 * sim.airy_front(time) / sim.airy_front(AIRY_END)


def shift_chart() -> str:
    return (
        base_axis()
        + ticks([(SHIFT_AT + SHIFT_T * n, f"${n}$") for n in (0, 2, 4, 6)])
        + words(117, 872, 38, INK, "$x$")
        + words(365, 1100, 32, INK, "$t$")
    )


def shift_curve(stop: float) -> np.ndarray:
    t = np.linspace(0, stop, 80)
    return np.column_stack([SHIFT_AT + SHIFT_T * t, shift_height(t)])


def straight() -> str:
    end = SHIFT_AT + SHIFT_T * AIRY_END
    return line(
        [(SHIFT_AT, BASE), (end, shift_height(AIRY_END))], GREY, 2, "(9pt, 6pt)"
    ) + words(400, 925, 32, GREY, "gaussiano")


def tracer(frame: int) -> str:
    """The curve behind the dot of the last two charts, and the dot."""
    if 883 <= frame < 1070:
        seen = smooth((frame - 883) / 13) * smooth((1070 - frame) / LEAVES)
        now = tau_now(max(frame, SPREADING))
        done, dot = tau_curve(0, now), tau_curve(now, now)[0]
        rest = smooth((frame - 932) / 16) * seen
        ahead = line(tau_curve(now, 3), faded(FAINT, rest), 2.4, "(9pt, 6pt)")
    elif frame >= 1069:
        seen = smooth((frame - 1068) / 7)
        now = airy_now(max(frame, AIRY))
        done, ahead = shift_curve(now), ""
        dot = done[-1]
    else:
        return ""
    ink = faded(INK, seen)
    return ahead + line(done, ink, 3) + circle(page(dot), 6.5, f'fill: rgb("{ink}")')


def count(frame: int) -> str:
    waves = sum(at <= frame for at in ADDED.values())
    return words(360, 658, 34, NOTE, f"{waves} onda{'s' if waves > 1 else ''}")


END = LAST + 100
CUES = (
    (18, 185, 7, lambda: omega_chart()),
    (22, 99, 7, lambda: maths(711, "-planck^2 / (2 m) (dif^2 psi) / (dif x^2) = E psi")),
    (22, 99, 7, lambda: maths(789, 'psi = A "e"^(upright(i) k x) + B "e"^(-upright(i) k x) quad k = ((2 m E) / planck^2)^(1 \\/ 2)', 36)),
    (99, 198, 7, lambda: maths(707, "p = k planck")),
    (99, 198, 7, lambda: maths(787, "lambda = (2 pi) / k = h / p", 46)),
    (191, 439, 7, lambda: spectrum_axes()),
    (198, 323, 7, lambda: maths(746, 'Psi_k (x, t) = A "e"^(upright(i) k x) "e"^(-upright(i) E_k t \\/ planck)')),
    (323, 452, 7, lambda: maths(746, "Psi(x, t) = script(integral) g(k) thin Psi_k (x, t) dif k")),
    (397, 438, 7, lambda: spectrum_width()),
    (439, 890, 7, lambda: omega_chart()),
    (452, 575, 7, lambda: maths(746, "omega(k) = E_k / planck = (planck k^2) / (2 m)")),
    (481, 890, 30, lambda: group_line()),
    (575, 691, 7, lambda: maths(711, 'v_"g" = (dif omega) / (dif k) = (planck k_0) / m = p / m')),
    (575, 691, 7, lambda: maths(788, "(dif chevron.l x chevron.r) / (dif t) = (chevron.l p chevron.r) / m", 37)),
    (691, 799, 7, lambda: maths(746, 'v_"f" = omega / k = (planck k) / (2 m)')),
    (715, 890, 30, lambda: phase_line()),
    (789, 890, 40, lambda: half_dot()),
    (799, 902, 7, lambda: maths(748, 'v_"f" = 1 / 2 v_"g"')),
    (883, 1070, 7, lambda: tau_chart()),
    (902, 999, 7, lambda: maths(707, "Delta x (t) = Delta x (0) sqrt(1 + (t \\/ tau)^2)", 46)),
    (902, 999, 7, lambda: maths(787, "tau = (2 m thin Delta x (0)^2) / planck", 44)),
    (999, 1081, 7, lambda: maths(748, "Delta x (t) >= sqrt((planck t) / m)")),
    (1003, 1070, 40, lambda: tau_bound()),
    (1069, END, 7, lambda: shift_chart()),
    (1081, 1185, 7, lambda: maths(746, 'Psi = "Ai"[B / planck^(2 \\/ 3) (x - (B^3 t^2) / (4 m^2))] thin "e"^(upright(i) theta(x, t))', 45)),
    (1145, END, 40, lambda: straight()),
    (1175, END, 26, lambda: words(545, 1003, 32, INK, "Airy")),
    (1185, END, 7, lambda: maths(711, 'x_"c" = (B^3 t^2) / (4 m^2)')),
    (1185, END, 7, lambda: maths(789, 'a = B^3 / (2 m^2) quad #text(size: 32pt)[(Berry y Balazs, 1979)]', 38)),
)  # fmt: skip


def heading() -> str:
    return level(126, 63, INK, "El paquete de ondas libre", x=73, align="left") + rule(
        72, 171, 1008, 171, FAINT, 1.6
    )


def scene_marks(frame: int) -> str:
    """What stays for a whole scene."""
    if frame < MOVING:
        return flat_axes()
    marks = deep_axes("$|Psi|$" if frame >= AIRY else "$Psi$")
    if RIDING <= frame < AIRY:
        marks += words(360, 658, 34, NOTE, "marco que viaja con el paquete")
    return marks


def paint(frame: int) -> np.ndarray:
    image = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    moving = flat(frame) if frame < MOVING else waterfall(frame)
    if ADDING <= frame < MOVING:
        moving += bars(frame) + count(frame)
    typeset.stamp(image, typeset.layer(moving + tracer(frame)))
    typeset.stamp(image, film.still(heading() + scene_marks(frame)))
    for start, stop, ramp, marks in CUES:
        if opacity := smooth(min((frame - start + 1) / ramp, (stop - frame) / LEAVES)):
            typeset.stamp(image, film.still(marks()), opacity)
    seen = smooth(min(frame + 2, LAST - frame) / 12)
    image += (1 - seen) * (canvas.PAPER - image)
    return np.rint(image).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("packet", reel, __doc__, SECONDS)

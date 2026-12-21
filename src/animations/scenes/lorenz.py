"""The Lorenz attractor drawn as one orbit, coloured by its speed."""

import numpy as np
from manim import (
    ManimColor,
    Rectangle,
    Scene,
    Typst,
    ValueTracker,
    VGroup,
    VMobject,
    linear,
)

from animations import lorenz_sim as lz

FPS = 30
SECONDS = 8.0
FADE = 0.5  # the whole page fades out over the last half second
RATE = 2.5  # simulated time units per second of video
DT = 0.005
STEPS = round(SECONDS * RATE / DT)
CHUNK = 6  # orbit points per stroke segment, each one colour
TRAIL_WIDTH = 8

TITLE = ManimColor("#1A0F4D")
TEXT = ManimColor("#2A2255")
SOFT = ManimColor("#8E87AC")
CITE = ManimColor("#7F79A0")

# The speed scale, sampled from the reference bar, dark to light.
SCALE = [
    "#2B106C", "#4D157E", "#6F1390", "#921687", "#B51D7A",
    "#CE2F65", "#E4454B", "#F6602F", "#FA861E", "#FCAD26", "#F9D542",
]  # fmt: skip


def scale_color(share: float) -> ManimColor:
    position = float(np.clip(share, 0, 1)) * (len(SCALE) - 1)
    low = int(min(position, len(SCALE) - 2))
    return ManimColor(SCALE[low]).interpolate(ManimColor(SCALE[low + 1]), position - low)


def text(markup: str, color, width: float, x: float, y: float) -> Typst:
    return Typst(markup, color=color, font_size=40).scale_to_fit_width(width).move_to([x, y, 0])


def equations() -> list[Typst]:
    lines = [
        Typst(f"$ {math} $", color=TEXT, font_size=40)
        for math in (
            "dot(x) = sigma (y - x)",
            "dot(y) = x (rho - z) - y",
            "dot(z) = x y - beta z",
        )
    ]
    factor = 2.75 / max(line.width for line in lines)
    return [
        line.scale(factor).move_to([0, y, 0])
        for line, y in zip(lines, (6.31, 5.91, 5.54))
    ]


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def segments(points: np.ndarray, speeds: np.ndarray) -> list[VMobject]:
    lo, hi = speeds.min(), speeds.max()
    out = []
    for start in range(0, len(points) - 1, CHUNK):
        piece = points[start : start + CHUNK + 1]
        mob = VMobject()
        mob.set_points_as_corners([[x, y, 0] for x, y in piece])
        mob.set_stroke(
            scale_color((speeds[start : start + CHUNK].mean() - lo) / (hi - lo)),
            width=TRAIL_WIDTH,
        )
        mob.set_fill(opacity=0)
        out.append(mob)
    return out


def bar(left: float, right: float, y: float, height: float) -> VGroup:
    slices = 60
    width = (right - left) / slices
    group = VGroup()
    for i in range(slices):
        group.add(
            Rectangle(
                width=width * 1.02,
                height=height,
                stroke_width=0,
                fill_color=scale_color((i + 0.5) / slices),
                fill_opacity=1,
            ).move_to([left + width * (i + 0.5), y, 0])
        )
    return group


class Lorenz(Scene):
    def construct(self):
        start = lz.settle(np.array([1.0, 1.0, 1.0]), 20.0, DT)
        orbit = lz.orbit(start, STEPS, DT)
        speeds = lz.speed(orbit)
        exponents = lz.lyapunov(start, 1000.0, DT)
        l1 = exponents[0]
        dimension = lz.kaplan_yorke(exponents)
        total = lz.SIGMA + 1 + lz.BETA

        chunks = segments(lz.page(orbit), speeds)
        trail = VGroup()
        clock = ValueTracker(0)

        def reveal(_):
            share = clock.get_value() / SECONDS
            count = max(1, int(share * len(chunks)))
            trail.submobjects = chunks[:count]

        trail.add_updater(reveal)

        page = VGroup(
            text("*Atractor de Lorenz*", TITLE, 5.25, 0, 7.525),
            text("E. N. Lorenz, _J. Atmos. Sci._ *20*, 130 (1963)", CITE, 5.35, 0, 7.025),
            *equations(),
            text(
                "$ sigma = 10, quad rho = 28, quad beta = 8\\/3 $",
                SOFT, 3.5, 0, 5.1,
            ),
            text("$ |bold(dot(x))| $", TEXT, 0.4, -2.3, -3.875),
            bar(-1.875, 1.875, -3.875, 0.15),
            text(comma(speeds.min(), 2), SOFT, 0.5, -1.875, -4.225),
            text(comma(speeds.max(), 1), SOFT, 0.5, 1.875, -4.225),
            text(
                f'$lambda_1 = "{comma(l1, 4)}", quad D_(K Y) = "{comma(dimension, 4)}"$',
                TEXT, 4.9, 0, -4.85,
            ),
            text(
                f'$sum_i lambda_i = minus "{comma(total, 3)}" = chevron.l nabla dot f chevron.r$:'
                " el volumen se contrae",
                TEXT, 6.06, 0, -5.35,
            ),
            text(
                "Runge-Kutta 4 #h(1.5em) · #h(1.5em) exponentes por Benettin con Gram-Schmidt",
                SOFT, 6.4, 0, -5.85,
            ),
        )
        veil = Rectangle(width=12, height=20, stroke_width=0, fill_color="#FFFFFF")
        veil.set_fill(opacity=0).set_z_index(100)

        def fade(rect):
            left = SECONDS - clock.get_value()
            rect.set_fill(opacity=float(np.clip(1 - left / FADE, 0, 1)) * 0.92)

        veil.add_updater(fade)

        self.add(page, trail, veil)
        self.play(
            clock.animate.set_value(SECONDS - 1 / FPS),
            run_time=SECONDS,
            rate_func=linear,
        )
        for mob in (trail, veil):
            mob.clear_updaters()

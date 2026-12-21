"""The Lorenz attractor drawn as one orbit, coloured by its speed."""

import numpy as np
from manim import Rectangle, Scene, ValueTracker, VGroup, linear

from animations import lorenz_sim as lz
from animations.page import (
    CITE,
    SOFT,
    TEXT,
    TITLE,
    bar,
    comma,
    equations,
    segments,
    text,
)

FPS = 30
SECONDS = 8.0
FADE = 0.5  # the whole page fades out over the last half second
RATE = 2.5  # simulated time units per second of video
DT = 0.005
STEPS = round(SECONDS * RATE / DT)
CHUNK = 6  # orbit points per stroke segment, each one colour
TRAIL_WIDTH = 8


class Lorenz(Scene):
    def construct(self):
        start = lz.settle(np.array([1.0, 1.0, 1.0]), 20.0, DT)
        orbit = lz.orbit(start, STEPS, DT)
        speeds = lz.speed(orbit)
        exponents = lz.lyapunov(start, 1000.0, DT)
        l1 = exponents[0]
        dimension = lz.kaplan_yorke(exponents)
        total = lz.SIGMA + 1 + lz.BETA

        shares = (speeds - speeds.min()) / (speeds.max() - speeds.min())
        chunks = segments(lz.page(orbit), shares, TRAIL_WIDTH, CHUNK)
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
            *equations(
                [
                    "dot(x) = sigma (y - x)",
                    "dot(y) = x (rho - z) - y",
                    "dot(z) = x y - beta z",
                ],
                (6.31, 5.91, 5.54),
                2.75,
            ),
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
                f'$sum_i lambda_i = "−{comma(total, 3)}" = chevron.l nabla dot f chevron.r$:'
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

"""Rössler's attractor drawn as one orbit, a shaded tube coloured by its speed."""

import numpy as np
from manim import ManimColor, Rectangle, Scene, ValueTracker, VGroup, linear

from animations import rossler_sim as ro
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
RATE = 25.0  # simulated time units per second of video
DT = 0.01
STEPS = round(SECONDS * RATE / DT)
CHUNK = 8  # orbit points per stroke segment, each one colour
START = (1.0, 1.0, 0.1)  # the orbit spirals out from here, unsettled

LAYERS = (
    (11, lambda c: c.interpolate(ManimColor("#3A2A44"), 0.45)),
    (8, lambda c: c.interpolate(ManimColor("#9A8E8E"), 0.22)),
    (3, lambda c: c.interpolate(ManimColor("#FFFFFF"), 0.3)),
)


class Rossler(Scene):
    def construct(self):
        orbit = ro.orbit(np.array(START), STEPS, DT)
        speeds = ro.speed(orbit)
        attractor = ro.settle(np.array(START), 400.0, DT)
        exponents = ro.lyapunov(attractor, 3000.0, DT)
        l1 = exponents[0]
        dimension = ro.chaos.kaplan_yorke(exponents)
        total = ro.divergence(ro.orbit(attractor, 200000, DT))

        long_speeds = ro.speed(ro.orbit(attractor, 200000, DT))
        low, high = long_speeds.min(), long_speeds.max()
        shares = np.clip((speeds - low) / (high - low), 0, 1)
        points = ro.page(orbit)
        layers = [
            segments(points, shares, width, CHUNK, shade) for width, shade in LAYERS
        ]
        trail = VGroup(*(VGroup() for _ in LAYERS))
        clock = ValueTracker(0)

        def reveal(_):
            share = clock.get_value() / SECONDS
            count = max(1, int(share * len(layers[0])))
            xy = ro.page(orbit[: count * CHUNK + 1], share)
            flat = np.column_stack([xy, np.zeros(len(xy))])
            for group, chunks in zip(trail.submobjects, layers):
                for index in range(count):
                    chunks[index].set_points_as_corners(
                        flat[index * CHUNK : index * CHUNK + CHUNK + 1]
                    )
                group.submobjects = chunks[:count]

        trail.add_updater(reveal)

        page = VGroup(
            text("*Atractor de Rössler*", TITLE, 5.56, 0, 7.525),
            text("O. E. Rössler, _Phys. Lett. A_ *57*, 397 (1976)", CITE, 6.5, 0, 7.025),
            *equations(
                [
                    "dot(x) = -y - z",
                    "dot(y) = x + a y",
                    "dot(z) = b + z (x - c)",
                ],
                (6.34, 5.95, 5.56),
                2.44,
            ),
            text(
                f'$ a = b = "{comma(ro.A, 1)}", quad c = "{comma(ro.C, 1)}" $',
                SOFT, 2.6, 0, 5.11,
            ),
            text("$ |bold(dot(x))| $", TEXT, 0.4, -2.3, -3.875),
            bar(-1.875, 1.875, -3.875, 0.15),
            text(comma(low, 2), SOFT, 0.5, -1.875, -4.225),
            text(comma(high, 1), SOFT, 0.375, 1.875, -4.225),
            text(
                f'$lambda_1 = "{comma(l1, 4)}", quad D_(K Y) = "{comma(dimension, 4)}"$',
                TEXT, 4.88, 0, -4.85,
            ),
            text(
                f'$sum_i lambda_i = "−{comma(-total, 3)}" = chevron.l nabla dot f chevron.r$:'
                " el volumen se contrae",
                TEXT, 5.95, 0, -5.36,
            ),
            text(
                "Runge-Kutta 4 #h(1.5em) · #h(1.5em) exponentes por Benettin con Gram-Schmidt",
                SOFT, 6.44, 0, -5.85,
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

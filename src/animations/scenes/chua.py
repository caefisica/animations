"""Chua's circuit drawn as one orbit, a shaded tube coloured by its speed."""

import numpy as np
from manim import ManimColor, Rectangle, Scene, ValueTracker, VGroup, linear

from animations import chua_sim as ch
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
RATE = 15.0  # simulated time units per second of video
DT = 0.005
STEPS = round(SECONDS * RATE / DT)
CHUNK = 8  # orbit points per stroke segment, each one colour
START = (1.1483, -0.0054, -0.2084)  # a point on the attractor

LAYERS = (
    (11, lambda c: c.interpolate(ManimColor("#3A2A44"), 0.45)),
    (8, lambda c: c.interpolate(ManimColor("#9A8E8E"), 0.22)),
    (3, lambda c: c.interpolate(ManimColor("#FFFFFF"), 0.3)),
)


class Chua(Scene):
    def construct(self):
        orbit = ch.orbit(np.array(START), STEPS, DT)
        speeds = ch.speed(orbit)
        attractor = ch.settle(np.array(START), 200.0, DT)
        exponents = ch.lyapunov(attractor, 1500.0, DT)
        l1 = exponents[0]
        dimension = ch.chaos.kaplan_yorke(exponents)
        long_orbit = ch.orbit(attractor, 200000, DT)
        total = ch.divergence(long_orbit)

        long_speeds = ch.speed(long_orbit)
        low, high = long_speeds.min(), long_speeds.max()
        shares = np.clip((speeds - low) / (high - low), 0, 1)
        points = ch.page(orbit)
        layers = [
            segments(points, shares, width, CHUNK, shade) for width, shade in LAYERS
        ]
        trail = VGroup(*(VGroup() for _ in LAYERS))
        clock = ValueTracker(0)

        def reveal(_):
            count = max(1, int(clock.get_value() / SECONDS * len(layers[0])))
            flat = np.column_stack([points[: count * CHUNK + 1], np.zeros(count * CHUNK + 1)])
            for group, chunks in zip(trail.submobjects, layers):
                for index in range(count):
                    chunks[index].set_points_as_corners(
                        flat[index * CHUNK : index * CHUNK + CHUNK + 1]
                    )
                group.submobjects = chunks[:count]

        trail.add_updater(reveal)

        page = VGroup(
            text("*Atractor de Chua*", TITLE, 5.56, 0, 7.525),
            text("T. Matsumoto, _IEEE Trans. CAS_ *31*, 1055 (1984)", CITE, 6.2, 0, 7.025),
            *equations(
                [
                    "dot(x) = alpha [y - x - g(x)]",
                    "dot(y) = x - y + z",
                    "dot(z) = -beta y",
                    "g(x) = m_1 x + (m_0 - m_1) (|x+1| - |x-1|) slash 2",
                ],
                (6.35, 5.925, 5.55, 5.15),
                6.43,
            ),
            text(
                f'$ alpha = "{comma(ch.ALPHA, 1)}", quad beta = "{comma(ch.BETA, 0)}", '
                'quad m_0 = "−8/7", quad m_1 = "−5/7" $',
                SOFT, 5.56, 0, 4.71,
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

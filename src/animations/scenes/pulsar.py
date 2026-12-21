"""Gravitational waves of the Hulse-Taylor pulsar: one orbit of r*h+ played twice."""

import numpy as np
from manim import (
    Circle,
    ImageMobject,
    Line,
    Rectangle,
    Scene,
    Square,
    ValueTracker,
    VGroup,
    linear,
)

from animations import pulsar_sim as sim
from animations import pulsar_view as view
from animations.page import SOFT, TEXT, TITLE, comma, text

FPS = 30
SECONDS = 6.0
FADE = 0.5
LOOP = 3.0  # one orbital period, shown twice
FRAMES = round(LOOP * FPS)
PINK, CYAN, DOT = "#F51F8C", "#00A9C3", "#7266BA"
FLOOR = "#B6B0CC"  # the border of the surface and its ticks


def px(x: float, y: float) -> list[float]:
    """Point of the 720x1280 reference frame in scene units."""
    return [(x - 360) / 80, (640 - y) / 80, 0]


class Pulsar(Scene):
    def construct(self):
        cache: dict[int, np.ndarray] = {}

        def frame(index: int) -> np.ndarray:
            index %= FRAMES
            if index not in cache:
                rgba = view.render(index / FRAMES, 1080, 1920)
                cache[index] = (rgba * 255).astype(np.uint8)
            return cache[index]

        surface = ImageMobject(frame(0), image_mode="RGBA")
        surface.set(width=9, height=16)
        clock = ValueTracker(0)

        def advance(mob):
            mob.pixel_array = frame(int(clock.get_value() * FPS))

        surface.add_updater(advance)

        half = sim.HALF_SIDE * view.PIXELS_PER_WAVE
        corners = [
            px(360 - half * 2**0.5 / 2 * 2**0.5, 641),
            px(360, 641 - half),
            px(360 + half * 2**0.5, 641),
            px(360, 641 + half),
        ]
        border = VGroup(*(
            Line(corners[i], corners[(i + 1) % 4], stroke_width=1.5, color=FLOOR)
            for i in range(4)
        ))
        centre = Circle(radius=0.04, stroke_width=0, fill_color=DOT, fill_opacity=1)
        centre.move_to(px(360, 641))

        page = VGroup(
            text("*Ondas gravitacionales*", TITLE, 6.15, 0, px(360, 45)[1]),
            text("púlsar binario de Hulse y Taylor", SOFT, 5.2, 0, px(360, 87)[1]),
            text(
                "$ h_+ = G / (c^4 r) (e_1^i e_1^j - e_2^i e_2^j) dot.double(Q)_(i j) (t - r\\/c) $",
                TEXT, 5.28, 0, px(360, 159)[1],
            ),
            text("$ Q_(i j) = mu (x_i x_j - 1/3 delta_(i j) r^2) $", TEXT, 3.5, 0, px(360, 242)[1]),
            text(
                "PSR B1913+16: #h(0.6em) "
                f'$m_1 = "{comma(sim.M1, 3)}" M_dot.circle, quad m_2 = "{comma(sim.M2, 3)}" M_dot.circle, '
                f'quad P = "{comma(sim.PERIOD_HOURS, 2)}" "h", quad e = "{comma(sim.ECCENTRICITY, 3)}"$',
                SOFT, 8.3, 0, px(360, 291)[1],
            ),
            text("$ y\\/lambda $", TEXT, 0.5, *px(197, 492)[:2]),
            text("$ x\\/lambda $", TEXT, 0.5, *px(237, 777)[:2]),
            text("$ r h_+ > 0 $", TEXT, 1.2, *px(310, 929)[:2]),
            text("$ r h_+ < 0 $", TEXT, 1.2, *px(480, 929)[:2]),
            text(
                f'$ lambda = c P = "{comma(sim.wavelength_au(), 1)}" "UA" $',
                SOFT, 2.2, 0, px(360, 983)[1],
            ),
        )
        for colour, x in ((PINK, 237), (CYAN, 421)):
            page.add(
                Square(0.16, stroke_width=0, fill_color=colour, fill_opacity=1).move_to(px(x, 929))
            )
        veil = Rectangle(width=12, height=20, stroke_width=0, fill_color="#FFFFFF")
        veil.set_fill(opacity=0).set_z_index(100)

        def fade(rect):
            left = SECONDS - clock.get_value()
            rect.set_fill(opacity=float(np.clip(1 - left / FADE, 0, 1)) * 0.92)

        veil.add_updater(fade)
        self.add(surface, border, centre, page, veil)
        self.play(
            clock.animate.set_value(SECONDS - 1 / FPS),
            run_time=SECONDS,
            rate_func=linear,
        )
        for mob in (surface, veil):
            mob.clear_updaters()

"""Liquid argon: 864 Lennard-Jones atoms, one tagged, and two charts of how they move."""

from pathlib import Path

import numpy as np
from manim import (
    Circle,
    DashedVMobject,
    ImageMobject,
    Line,
    ManimColor,
    Rectangle,
    Scene,
    Typst,
    ValueTracker,
    VGroup,
    VMobject,
    linear,
)

from animations import argon_sim as sim
from animations import argon_view as view
from animations.page import comma, text

FPS = 30
SECONDS = 26.8
FRAMES = round(SECONDS * FPS)
RUN_FRAMES = 1000  # the run is longer than the reel so the curve reaches 100 ps
FADE_IN, FADE_OUT = 0.5, 0.5
LAG_FRAMES = 17  # the 2 ps displacements of the histogram
INK = "#111111"
GREY = "#909090"
BLUE = "#2A4B8D"
FILL = "#DDE4F0"
RED = "#B8372B"
LINE = "#8E8E8E"
CACHE = Path("media/argon_traj.npy")

# (start, stop, words) of the three captions, in seconds.
CAPTIONS = [
    (0.0, 5.7, "cada bola es un átomo de argón, y se mueve como se movió de verdad"),
    (6.0, 10.0, "el rojo es uno cualquiera; detrás lleva su camino"),
    (11.0, 16.0, "se mueve mucho y avanza poco: eso es ser un líquido"),
]

PANEL = (65, 130, 655, 720)  # left, top, right, bottom of the 3D view
CUBE = [  # edges of the box seen from inside, in reference pixels
    ((337, 365), (337, 720)),
    ((337, 365), (65, 225)),
    ((337, 365), (655, 238)),
    ((65, 225), (383, 130)),
    ((383, 130), (383, 335)),
    ((337, 490), (65, 605)),
    ((337, 490), (655, 625)),
    ((337, 720), (655, 622)),
]
H0, H1, HBASE = 93, 627, 930  # histogram axis: left, right, baseline
H_PX = 133.0  # pixels per unit of density
A0, A1, ABASE = 93, 627, 1090  # alpha axis: left, right, zero line
A_PX = 680.0  # pixels per unit of alpha_2


def px(x: float, y: float) -> list[float]:
    """Point of the 720x1280 reference frame in scene units."""
    return [(x - 360) / 80, (640 - y) / 80, 0]


def alpha_x(ps: float) -> float:
    return A0 + (np.log10(ps) + 1) / 3 * (A1 - A0)


def hist_x(s: float) -> float:
    return H0 + s / 3 * (H1 - H0)


def stroke(points: list[list[float]], color: str, width: float) -> VMobject:
    mob = VMobject()
    mob.set_points_as_corners(points)
    mob.set_stroke(ManimColor(color), width=width).set_fill(opacity=0)
    return mob


def left_text(markup: str, color: str, x: float, y: float, scale: float) -> Typst:
    mob = Typst(markup, color=color, font_size=40).scale(scale)
    return mob.move_to([0, y, 0]).align_to([x, 0, 0], [-1, 0, 0])


def right_text(markup: str, color: str, x: float, y: float, scale: float) -> Typst:
    mob = Typst(markup, color=color, font_size=40).scale(scale)
    return mob.move_to([0, y, 0]).align_to([x, 0, 0], [1, 0, 0])


def centred(markup: str, color: str, x: float, y: float, scale: float) -> Typst:
    return Typst(markup, color=color, font_size=40).scale(scale).move_to([x, y, 0])


class Argon(Scene):
    def construct(self):
        path = sim.trajectory(RUN_FRAMES, CACHE)
        tagged = view.pick_tagged(path, (412, 268))
        lags = sim.lag_grid(RUN_FRAMES)
        alpha = sim.non_gaussian(path, lags)
        lag_ps = lags * sim.FRAME_PS
        peak = int(alpha.argmax())
        clock = ValueTracker(0)

        def now() -> float:
            return clock.get_value()

        def index() -> int:
            return min(int(now() * FPS), FRAMES - 1)

        cache: dict[int, np.ndarray] = {}

        def panel(frame: int) -> np.ndarray:
            if frame not in cache:
                rgb = view.render(path, frame, tagged)
                cache[frame] = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
            return cache[frame]

        atoms = ImageMobject(panel(0), image_mode="RGBA").set(width=7.375, height=7.375)
        atoms.move_to(px(360, 425))
        atoms.add_updater(lambda mob: setattr(mob, "pixel_array", panel(index())))
        cube = VGroup(*(Line(px(*a), px(*b), stroke_width=2.2, color=LINE) for a, b in CUBE))

        title = text("*Argón líquido*", INK, 4.35, 0, px(360, 52)[1])
        subtitle = text(
            f"{sim.N} átomos #h(2.4em) {comma(94.4, 1)} K", GREY, 2.6, 0, px(360, 87)[1]
        )

        unit = Typst("*_t_ = 43,2 ps*", font_size=40).width
        clock_scale = 2.44 / unit
        backing = Rectangle(
            width=2.9, height=0.7, stroke_width=0, fill_color="#FFFFFF", fill_opacity=0.7
        ).move_to(px(548, 163))
        readout = right_text("*_t_ = 0,0 ps*", INK, px(645, 0)[0], px(0, 163)[1], clock_scale)

        def tick(mob):
            ps = index() * sim.FRAME_PS
            mob.become(
                right_text(f"*_t_ = {comma(ps, 1)} ps*", INK, px(645, 0)[0], px(0, 163)[1], clock_scale)
            )

        readout.add_updater(tick)

        # Captions share one scale, set by the longest of them to the measured width.
        caption_scale = 6.6 / Typst(CAPTIONS[2][2], font_size=40).width
        captions = []
        for start, stop, words in CAPTIONS:
            mob = Typst(words, color=INK, font_size=40).scale(caption_scale).move_to(px(360, 648))

            def show(m, start=start, stop=stop):
                t = now()
                m.set_opacity(float(np.clip(min(t - start, stop - t) / 0.25, 0, 1)))

            mob.add_updater(show)
            captions.append(mob)

        # Chart 1: displacements over 2 ps against the random (Maxwell) curve.
        s_grid = np.linspace(0, 3, 121)
        random_curve = [px(hist_x(s), HBASE - H_PX * f)[:2] + [0] for s, f in zip(s_grid, sim.maxwell(s_grid))]
        fill = VMobject()
        fill.set_points_as_corners(
            [px(hist_x(0), HBASE), *random_curve, px(hist_x(3), HBASE)]
        )
        fill.set_fill(ManimColor(FILL), opacity=1).set_stroke(width=0)
        dashed = DashedVMobject(
            stroke(random_curve, BLUE, 2.2), num_dashes=70, dashed_ratio=0.6
        )
        measured = VMobject()

        def histogram(mob):
            centres, density = sim.displacement_density(path, index(), LAG_FRAMES)
            xs = np.concatenate([[0], centres, [3]])
            ys = np.concatenate([[0], density, [0]])
            mob.set_points_as_corners([px(hist_x(s), HBASE - H_PX * f) for s, f in zip(xs, ys)])
            mob.set_stroke(ManimColor(INK), width=3.2).set_fill(opacity=0)

        measured.add_updater(histogram)
        histogram(measured)
        axis1 = Line(px(H0, HBASE), px(H1, HBASE), stroke_width=1.2, color=INK)
        ticks1 = VGroup(
            *(Line(px(hist_x(v), HBASE), px(hist_x(v), HBASE + 7), stroke_width=1.2, color=INK) for v in range(4)),
            *(centred(f"{v}", "#444444", px(hist_x(v), 0)[0], px(0, 946)[1], 0.45) for v in range(4)),
        )

        # Chart 2: how far they stray, against time on a log axis.
        curve = [px(alpha_x(t), ABASE - A_PX * a) for t, a in zip(lag_ps, alpha)]
        reach = np.array([point[0] for point in curve])
        ghost = stroke(curve, "#C6C6C6", 2.2)
        drawn = VMobject()
        dot = Circle(radius=0.075, stroke_width=0, fill_color=ManimColor(RED), fill_opacity=1)

        def progress(mob):
            ps = max(index() * sim.FRAME_PS, lag_ps[0])
            upto = int(np.searchsorted(lag_ps, ps, side="right"))
            upto = max(upto, 1)
            known = list(curve[:upto])
            if upto < len(curve):
                share = (np.log(ps) - np.log(lag_ps[upto - 1])) / (np.log(lag_ps[upto]) - np.log(lag_ps[upto - 1]))
                known.append([c0 + share * (c1 - c0) for c0, c1 in zip(curve[upto - 1], curve[upto])])
            if len(known) < 2:
                known = [curve[0], curve[0]]
            mob.set_points_as_corners(known)
            mob.set_stroke(ManimColor(RED), width=3.2).set_fill(opacity=0)
            dot.move_to(known[-1])

        drawn.add_updater(progress)
        progress(drawn)
        axis2 = Line(px(A0, ABASE), px(A1 - 9, ABASE), stroke_width=1.2, color="#9A9A9A")
        rule = Line(px(A0, 993), px(A0, 1092), stroke_width=1.2, color=INK)
        ticks2 = VGroup(
            *(Line(px(alpha_x(v), 1092), px(alpha_x(v), 1099), stroke_width=1.2, color=INK) for v in (0.1, 1, 10, 100)),
            Line(px(A0, 1022), px(A0 - 7, 1022), stroke_width=1.2, color=INK),
        )
        labels2 = VGroup(
            right_text("0,1", "#333333", px(84, 0)[0], px(0, 1022)[1], 0.45),
            right_text("0 = azar", "#333333", px(84, 0)[0], px(0, 1090)[1], 0.45),
            *(
                centred(label, "#333333", px(alpha_x(v), 0)[0], px(0, 1112)[1], 0.45)
                for label, v in (("0,1", 0.1), ("1", 1), ("10", 10), ("100", 100))
            ),
            centred("picosegundos", "#A8A8A8", 0, px(0, 1136)[1], 0.42),
        )
        marker = Circle(radius=0.14, stroke_width=2.4, color=ManimColor(RED), fill_opacity=0)
        marker.move_to(curve[peak])
        peak_ps = lag_ps[peak]

        def annotate(mob):
            t = now()
            mob.set_opacity(float(np.clip(min(t - 2.6, 13.4 - t) / 0.25, 0, 1)))

        note_peak = right_text(
            f"*más se apartan a los {comma(round(peak_ps, 1), 1)} ps*", RED, px(627, 0)[0], px(0, 1010)[1], 0.6
        )
        note_back = right_text("*y vuelven al azar*", RED, px(627, 0)[0], px(0, 1008)[1], 0.6)
        note_peak.add_updater(annotate)

        def returns(mob):
            mob.set_opacity(float(np.clip((now() - 14.0) / 0.25, 0, 1)))

        note_back.add_updater(returns)
        marker.add_updater(lambda m: m.set_opacity(float(index() * sim.FRAME_PS >= peak_ps)))

        page = VGroup(
            title,
            subtitle,
            left_text("*¿se mueven al azar?*", INK, px(93, 0)[0], px(0, 745)[1], 0.58),
            left_text("*cuánto se apartan*", INK, px(93, 0)[0], px(0, 971)[1], 0.58),
            right_text("*medido*", INK, px(627, 0)[0], px(0, 781)[1], 0.5),
            right_text("*azar*", BLUE, px(627, 0)[0], px(0, 804)[1], 0.5),
            text(
                "numpy #h(3em) Lennard-Jones #h(3em) NVE sin termóstato",
                "#909090", 6.0, 0, px(0, 1173)[1],
            ),
        )
        veil = Rectangle(width=12, height=20, stroke_width=0, fill_color="#FFFFFF")
        veil.set_fill(opacity=0).set_z_index(100)

        def fade(rect):
            t = now()
            gone = np.clip(1 - (SECONDS - t) / FADE_OUT, 0, 1) * 0.92
            came = np.clip(1 - t / FADE_IN, 0, 1) * 0.92
            rect.set_fill(opacity=float(max(gone, came)))

        veil.add_updater(fade)
        self.add(
            atoms, cube, backing, readout, *captions, page,
            fill, dashed, measured, axis1, ticks1,
            ghost, drawn, dot, axis2, rule, ticks2, labels2, marker, note_peak, note_back,
            veil,
        )
        self.play(clock.animate.set_value(SECONDS - 1 / FPS), run_time=SECONDS, rate_func=linear)
        for mob in (atoms, readout, measured, drawn, note_peak, note_back, marker, veil, *captions):
            mob.clear_updaters()

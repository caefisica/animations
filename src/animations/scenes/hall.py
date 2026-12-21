"""Hall effect: a magnetic field pushes the carriers to one edge and builds V_H."""

import numpy as np
from manim import (
    UP,
    DashedLine,
    ManimColor,
    Rectangle,
    Scene,
    Typst,
    ValueTracker,
    VGroup,
    linear,
)

from animations import theme
from animations.balls import BallCloud
from animations.chart import Chart
from animations.hall_sim import Slab, simulate

FPS = 30
SECONDS = 16.0
B_ON = 2.0  # the magnet turns on
FLIP = 9.0  # the carriers become positive
SLAB = Slab()
CENTER = UP * theme.SCENE_Y
CARRIERS = 260
TAU = 0.6
CHART = Chart(x_max=SECONDS, y_min=-1.3, y_max=1.3)
HOLE_COLOR = theme.FIELD
CROSS_OPACITY = 0.35
FADE = 0.4  # seconds to cross-fade the notes

NOTES = [
    (0.0, B_ON, "corriente sin campo magnético"),
    (B_ON, FLIP, "$B$ desvía los electrones: aparece $V_H$"),
    (FLIP, SECONDS, "con cargas positivas, $V_H$ cambia de signo"),
]


def ion_lattice() -> np.ndarray:
    xs = np.linspace(-SLAB.half_width + 0.4, SLAB.half_width - 0.4, 8)
    zs = np.linspace(-SLAB.half_height + 0.4, SLAB.half_height - 0.4, 4)
    return np.array([[x, 0.0, z] for x in xs for z in zs])


def field_crosses() -> VGroup:
    """B points away from the viewer: a grid of crosses behind the carriers."""
    marks = VGroup()
    for x in np.linspace(-SLAB.half_width + 0.8, SLAB.half_width - 0.8, 5):
        for z in np.linspace(-SLAB.half_height + 0.8, SLAB.half_height - 0.8, 2):
            marks.add(
                Typst("$ times $", color=theme.FIELD, font_size=theme.LABEL_SIZE)
                .move_to([x, z, 0])
                .shift(CENTER)
                .set_z_index(-10)
            )
    return marks


def hall_curve(values: np.ndarray, upto: int):
    count = max(upto, 2)
    return CHART.curve(np.arange(count) / FPS, values[:count], theme.ACCENT)


def note_opacity(t: float, start: float, end: float) -> float:
    rise = np.clip((t - start) / FADE, 0, 1) if start > 0 else 1.0
    fall = np.clip((end - t) / FADE, 0, 1) if end < SECONDS else 1.0
    return float(min(rise, fall))


class Hall(Scene):
    def construct(self):
        frames = int(SECONDS * FPS)
        run = simulate(
            CARRIERS,
            frames,
            1 / FPS,
            TAU,
            accel=1.0,
            b=-2.0,
            thermal=1.0,
            slab=SLAB,
            seed=6,
            b_on_at=B_ON,
            flip_at=FLIP,
        )
        padded = np.pad(run.hall_field, 7, mode="edge")
        hall = np.convolve(padded, np.ones(15) / 15, mode="valid")

        heading = theme.title("Efecto Hall")
        formula = theme.formula("R_H = -1 \\/ (n e)")
        notes = [
            theme.note(text).move_to(UP * theme.NOTE_Y) for _, _, text in NOTES
        ]

        depth = np.random.default_rng(1).uniform(-1, 1, CARRIERS)

        def points(i: int) -> np.ndarray:
            xz = run.positions[i]
            return np.column_stack([xz[:, 0], depth, xz[:, 1]])

        ions = BallCloud(ion_lattice(), 0.15, theme.SPHERE_DARK).view(0, 0)
        ions.shift(CENTER)
        carriers = BallCloud(points(0), 0.1, theme.ACCENT, z_offset=1000)
        outline = Rectangle(
            width=2 * SLAB.half_width + 0.3,
            height=2 * SLAB.half_height + 0.3,
            color=theme.MUTED,
            stroke_width=2,
        ).move_to(CENTER)
        crosses = field_crosses()
        field_label = Typst("$ E $ →", color=theme.FIELD, font_size=theme.LABEL_SIZE)
        field_label.move_to(
            [theme.LEFT_EDGE + field_label.width / 2, theme.CORNER_Y, 0]
        )
        b_label = Typst("$ B times $", color=theme.FIELD, font_size=theme.LABEL_SIZE)
        b_label.move_to([theme.RIGHT_EDGE - b_label.width / 2, theme.CORNER_Y, 0])

        # The pile-up shows as signs on the walls: the sign follows V_H.
        edge = SLAB.half_height + 0.4
        signs = {
            (side, sign): Typst(
                f'$ {" ".join([sign] * 7)} $', color=theme.INK, font_size=theme.LABEL_SIZE
            ).move_to(CENTER + UP * side * (edge + 0.1))
            for side in (1, -1)
            for sign in ("+", "-")
        }

        zero = DashedLine(
            CHART.point(0, 0), CHART.point(SECONDS, 0), color=theme.MUTED, stroke_width=2
        )
        axes = CHART.axes([0, 5, 10, 15], '$ t " (s)" $', "$ V_H $")
        clock = ValueTracker(0)

        def now() -> float:
            return clock.get_value()

        def step(group):
            i = min(int(now() * FPS), frames - 1)
            group.points3d = points(i)
            group.base = ManimColor(HOLE_COLOR if run.charge[i] > 0 else theme.ACCENT)
            group.view(0, 0).shift(CENTER)

        def refresh_text(_):
            t = now()
            for note, (start, end, _) in zip(notes, NOTES):
                note.set_opacity(note_opacity(t, start, end))
            level = float(np.clip(abs(hall[min(int(t * FPS), frames - 1)]), 0, 1))
            positive_up = hall[min(int(t * FPS), frames - 1)] < 0
            for (side, sign), row in signs.items():
                row.set_opacity(
                    level if (sign == "+") == (positive_up == (side > 0)) else 0
                )
            on = 1.0 if t >= B_ON else 0.0
            b_label.set_opacity(on)
            for mark in crosses:
                mark.set_opacity(CROSS_OPACITY * on)

        carriers.add_updater(step)
        curve = hall_curve(hall, 2)
        curve.add_updater(lambda c: c.become(hall_curve(hall, int(now() * FPS))))
        driver = VGroup().add_updater(refresh_text)

        self.add(heading, formula, driver, *notes, outline, crosses, ions, carriers)
        self.add(field_label, b_label, zero, axes, curve, *signs.values())
        self.play(
            clock.animate.set_value(SECONDS - 1 / FPS),
            run_time=SECONDS,
            rate_func=linear,
        )
        for mob in (carriers, curve, driver):
            mob.clear_updaters()

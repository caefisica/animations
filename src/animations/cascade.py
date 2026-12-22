"""Render the energy cascade reel: `python -m animations.cascade [--out DIR]`."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, film, typeset
from animations.film import BLUE, INK, NOTE, RED, Frame, decimal
from animations.marks import area, circle, curve, faded, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 30
LAST = SECONDS * FPS - 1
DATA, SHOTS = Path("media/cascade"), Path("media/cascade-shots")
PALE, FAINT = "#808080", "#949494"
LEAVES = 7  # frames

# Scenes start at these frames.
BREAKING, MODEL, SPECTRUM, FLUX, LOSS, END = 121, 300, 480, 630, 765, LAST + 100
# Top, left and side of the picture, across the page and in its box.
PAGE, BOX = np.array([270, 0, 1080]), np.array([165, 195, 690])
SHRINKS = (120, 144)

LOSSES = Frame(195, 990, 990, 1350)
SHELLS = Frame(188, 998, 225, 1036)
DECADE, FIRST = 91.5, 201  # page pixels, for the wave numbers
INERTIAL = slice(3, 16)  # shells far from both the force and the viscosity
SETTLED = 1e-5  # viscosities up to here have a wide inertial range
SPACE = "#h(1em)"


@dataclass(frozen=True)
class Runs:
    """The shell model at every viscosity, from the largest to the smallest."""

    viscosity: np.ndarray
    energy: np.ndarray
    flux: np.ndarray
    given: np.ndarray
    lost: np.ndarray

    @property
    def settled(self) -> np.ndarray:
        return self.viscosity < 1.01 * SETTLED

    @property
    def exponent(self) -> float:
        """Slope of the energy of the shells at the smallest viscosity."""
        energy = np.log2(self.energy[-1, INERTIAL])
        return -np.polyfit(np.arange(INERTIAL.start, INERTIAL.stop), energy, 1)[0]

    @property
    def balance(self) -> float:
        """Largest gap between the energy put in and the energy lost."""
        return np.abs(self.lost / self.given - 1)[self.settled].max()


@lru_cache(maxsize=1)
def runs() -> Runs:
    with np.load(DATA / "shells.npz") as data:
        return Runs(**data)


@lru_cache(maxsize=1)
def losses() -> tuple[np.ndarray, np.ndarray]:
    with np.load(DATA / "loss.npz") as data:
        return data["time"], 1e3 * data["loss"]


def power(exponent: int) -> str:
    return f"$10^({exponent})$"


def loss_points() -> np.ndarray:
    time, loss = losses()
    return np.column_stack([195 + 79.5 * time, LOSSES.base - 25.8 * loss])


def loss_axes() -> str:
    axes = film.axes(
        [(195 + 79.5 * t, str(t)) for t in range(0, 11, 2)],
        [(LOSSES.base - 25.8 * e, str(e)) for e in (0, 5, 10)],
        "",
        "disipación $bold(epsilon times 10^3)$",
        (131, 1170),
        LOSSES,
        32,
        32,
        34,
    )
    title = level(1418, 34, INK, "*tiempo $bold(t)$*", x=592)
    return curve(loss_points(), "#D6D6D6", 2.5) + axes + title


def loss_now(frame: int) -> str:
    """The part of the curve that has passed, and the clock of the flow."""
    if not BREAKING <= frame < MODEL:
        return ""
    points = loss_points()[: frame + 1]
    seen = smooth(min((frame - 144) / 16, (MODEL - frame) / LEAVES))
    marks = curve(points, faded(BLUE, seen), 4)
    marks += circle(points[-1], 9, f'fill: rgb("{faded(RED, seen)}")')
    clock = smooth(min((frame - 122) / 7, (MODEL - frame) / LEAVES))
    text = f"$t = {decimal(frame / FPS, 1)}$"
    return marks + level(212, 36, faded(INK, clock), text, x=225, align="left")


def largest_loss() -> str:
    time, loss = losses()
    top = loss.argmax()
    ours = f"$epsilon = {decimal(loss[top] / 1e3, 4)}$ en $t = {decimal(time[top], 1)}$"
    return level(1591, 30.4, NOTE, f"máximo: {ours}")


def wave(k: np.ndarray) -> np.ndarray:
    return FIRST + DECADE * np.log10(k)


def wave_ticks() -> list[tuple[float, str]]:
    return [(FIRST + DECADE * n, power(n)) for n in range(0, 9, 2)]


def energy_height(energy: np.ndarray) -> np.ndarray:
    return SHELLS.base - 62.4 * (np.log10(energy) + 14)


def spectrum_axes() -> str:
    ys = [(SHELLS.base - 62.4 * (n + 14), power(n)) for n in range(-14, -1, 2)]
    title = "energía de la capa $bold(chevron.l|u_n|^2 chevron.r)$"
    return film.axes(wave_ticks(), ys, "", title, (77, 630), SHELLS, 32, 32, 37) + (
        level(1108, 37.7, INK, "*número de onda $bold(k_n = 1\\/ell_n)$*", x=592)
    )


def kolmogorov() -> str:
    """The -2/3 law, a little above the curves."""
    k = np.array([4, 1.8e6])
    line = 5.5e-3 * (k / k[0]) ** (-2 / 3)
    ends = np.column_stack([wave(k), energy_height(line)])
    return film.dashed(*ends, RED) + level(485, 41, RED, "$k^(-2\\/3)$", x=752)


def tint(run: int) -> str:
    """Pale for the largest viscosity, almost black for the smallest."""
    stops = np.array([(0x7E, 0xA3, 0xD6), (0x1F, 0x4E, 0x9E), (0x04, 0x16, 0x40)])
    at = 2 * run / (len(runs().viscosity) - 1)
    colour = [np.interp(at, (0, 1, 2), stops[:, i]) for i in range(3)]
    return "#" + "".join(f"{round(c):02X}" for c in colour)


def spectrum(run: int) -> str:
    k = 2.0 ** np.arange(runs().energy.shape[1])
    energy = runs().energy[run]
    known = energy > 1e-30
    x, y = wave(k[known]), energy_height(energy[known])
    out = int(np.argmax(y > SHELLS.base))
    edge = np.interp(SHELLS.base, y[out - 1 : out + 1], x[out - 1 : out + 1])
    points = np.column_stack([x[:out], y[:out]])
    return curve(np.vstack([points, (edge, SHELLS.base)]), tint(run), 2.15)


def flux_axes() -> str:
    ys = [(1002 - 621 * n / 5, comma(n / 5, 1)) for n in range(7)]
    title = "flujo \\/ disipación, $bold(Pi_n \\/ epsilon)$"
    return film.axes(wave_ticks(), ys, "", title, (108, 630), SHELLS, 32, 32, 37) + (
        level(1108, 37.7, INK, "*número de onda $bold(k_n)$*", x=592)
    )


def balanced() -> str:
    return film.dashed((SHELLS.left, 381), (SHELLS.right, 381), RED)


def flux(run: int) -> str:
    seen = np.isfinite(runs().flux[run])
    share = runs().flux[run, seen] / runs().lost[run]
    k = 2.0 ** np.arange(len(share))
    return curve(np.column_stack([wave(k), 1002 - 621 * share]), tint(run), 2.15)


def viscosity(value: np.ndarray) -> np.ndarray:
    return 231 - 90.1 * (np.log10(value) + 2)


def viscosity_axes() -> str:
    xs = [(231 + 90.1 * (n - 2), power(-n)) for n in range(2, 11, 2)]
    ys = [(SHELLS.base - 507 * n / 5, comma(n / 5, 1)) for n in range(9)]
    few = np.array([(203, 225), (484, 225), (484, 1035), (203, 1035)])
    title = "disipación $bold(epsilon times 10^3)$"
    return (
        area(few, "#EDEDED")
        + level(975, 28, FAINT, "pocas capas activas", x=343)
        + film.axes(xs, ys, "", title, (108, 630), SHELLS, 32, 32, 37)
        + level(1108, 37.7, INK, "*viscosidad $bold(nu)$*", x=592)
    )


def loss_mean() -> str:
    y = SHELLS.base - 507e3 * runs().lost[runs().settled].mean()
    return film.dashed((SHELLS.left, y), (SHELLS.right, y), RED)


def dot(run: int) -> str:
    y = SHELLS.base - 507e3 * runs().lost[run]
    return circle((viscosity(runs().viscosity[run]), y), 8, f'fill: rgb("{BLUE}")')


def constant() -> str:
    lost = 1e3 * runs().lost[runs().settled]
    mean, spread = decimal(lost.mean(), 2), decimal(lost.std(), 2)
    return formula(
        1168, 56.7, RED, f"epsilon = ({mean} plus.minus {spread}) times 10^(-3)"
    )


def exponent() -> str:
    text = f"exponente medido: {comma(runs().exponent, 2)} {SPACE} (Kolmogorov: 0,67)"
    return level(1329, 35.9, INK, text)


def balance() -> str:
    gap = int(np.ceil(100 * runs().balance))
    text = f"forzamiento fijo en la capa $n = 0$; inyección y disipación coinciden al {gap}#h(0.17em)%"
    return level(1434, 29.8, FAINT, text)


def numbers() -> str:
    deepest = int(np.isfinite(runs().energy[-1]).sum())
    return level(1458, 32, FAINT, (
        "$k_n = 2^n, quad a = 1, quad b = c = -1/2$ "
        f"{SPACE} ({len(runs().viscosity)} viscosidades, hasta {deepest} capas)"
    ))  # fmt: skip


SABRA = (
    "(dif u_n) / (dif t) = underbrace(upright(i) \\(a k_(n+1) u_(n+2) "
    'macron(u)_(n+1) + dots.c\\), "transferencia entre capas")'
)
REST = '- underbrace(nu k_n^2 u_n, "viscosidad") quad + quad underbrace(f_n, "fuerza")'

# (start, stop, frames to come, marks)
CUES = (
    (12, 120, 16, lambda: level(1457, 70.5, INK, "*La cascada de energía*")),
    (13, 120, 16, lambda: level(1518, 41.9, RED, "de los remolinos grandes a los pequeños")),
    (35, 120, 18, lambda: level(1580, 29.8, FAINT, f"Richardson (1922) {SPACE} Kolmogorov (1941)")),
    (54, 120, 17, lambda: level(1656, 29.9, PALE, "simulación directa de las ecuaciones de Navier–Stokes")),
    (132, 300, 15, lambda: level(82, 52.2, INK, "Un remolino que se rompe")),
    (141, 300, 17, lambda: level(902, 31.2, NOTE, f"vórtice de Taylor–Green {SPACE} Reynolds = 1600 {SPACE} $256^3$ puntos")),
    (144, 300, 17, loss_axes),
    (151, 300, 16, lambda: level(1447, 30.1, FAINT, "superficies: zonas de vorticidad $|bold(omega)|$ alta (giro local del fluido)")),
    (189, 300, 17, lambda: level(1499, 35.4, INK, "el remolino grande se rompe en tubos cada vez más finos")),
    (207, 300, 17, lambda: level(1542, 35.4, INK, "y la energía se disipa cada vez más deprisa")),
    (252, 300, 19, largest_loss),
    (319, 480, 16, lambda: level(81, 52.3, INK, "El modelo de capas de Sabra")),
    (335, 480, 18, lambda: formula(945, 47.2, RED, SABRA)),
    (349, 480, 18, lambda: level(1234, 35.4, INK, "$u_n$: velocidad de los remolinos de tamaño $ell_n = 2^(-n)$")),
    (365, 480, 18, lambda: formula(1088, 42.8, RED, REST)),
    (395, 480, 18, lambda: level(1296, 28.6, NOTE, "la transferencia solo reparte energía entre capas vecinas: no la crea ni la destruye")),
    (419, 480, 18, lambda: level(1338, 30.9, NOTE, "la viscosidad $nu$ la convierte en calor, sobre todo en las capas pequeñas ($k_n^2$)")),
    (443, 480, 17, lambda: level(1382, 31.4, NOTE, "la fuerza inyecta energía solo en la capa grande, $n = 0$")),
    (455, 480, 16, numbers),
    (481, 630, 8, lambda: level(82, 52.2, INK, "Energía en cada escala")),
    (481, 630, 8, spectrum_axes),
    (490, 630, 15, lambda: level(151, 30.9, NOTE, "modelo de capas de Sabra: la capa $n$ son los remolinos de tamaño $ell_n = 2^(-n)$")),
    (500, 630, 15, lambda: level(1389, 31.1, PALE, "cada curva es una viscosidad, de $10^(-2)$ (claro) a $10^(-10)$ (oscuro)")),
    (552, 630, 16, kolmogorov),
    (567, 630, 18, lambda: formula(1169, 60.6, RED, "chevron.l|u_n|^2 chevron.r prop k_n^(-2\\/3)")),
    (582, 630, 18, lambda: level(1252, 35.8, NOTE, "equivale al espectro de Kolmogorov $E(k) prop k^(-5\\/3)$")),
    (597, 630, 17, exponent),
    (605, 630, 15, lambda: level(1432, 31.2, PALE, "la diferencia con $2\\/3$ se debe a la intermitencia")),
    (631, 765, 8, lambda: level(82, 52.2, INK, "Flujo de energía entre escalas")),
    (631, 765, 8, flux_axes),
    (640, 765, 14, lambda: level(151, 30.4, NOTE, "$Pi_n$: energía por unidad de tiempo que pasa de la capa $n$ a las más pequeñas")),
    (689, 765, 14, lambda: level(1388, 31.4, PALE, "menos viscosidad $=>$ meseta más larga")),
    (707, 765, 16, balanced),
    (708, 765, 16, lambda: formula(1168, 63, RED, "Pi_n = epsilon")),
    (722, 765, 17, lambda: level(1250, 35.2, NOTE, "la energía atraviesa las escalas intermedias sin perderse")),
    (735, 765, 16, lambda: level(1329, 35.2, INK, "cae a cero solo donde actúa la viscosidad")),
    (766, END, 8, lambda: level(81, 52.4, INK, "La disipación no depende de $nu$")),
    (766, END, 8, viscosity_axes),
    (775, END, 14, lambda: level(149, 31.3, NOTE, "$epsilon = nu sum_n k_n^2 chevron.l|u_n|^2 chevron.r$: energía convertida en calor por unidad de tiempo")),
    (781, END, 13, balance),
    (842, END, 17, loss_mean),
    (843, END, 17, constant),
    (857, END, 16, lambda: level(1250, 35.3, NOTE, "la misma disipación a lo largo de cinco décadas de viscosidad")),
    (870, END, 12, lambda: level(1329, 34.4, INK, "_anomalía disipativa_: la viscosidad fija dónde se disipa,") + level(1372, 34.4, INK, "no cuánto")),
)  # fmt: skip

# The runs come in one by one, slowly at the ends: the frame where the first one
# is half visible, and how many frames after it each run appears.
SWEEP = (0, 15, 20, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 61, 66)
SLOWER = (0, 16, 22, 26, 30, 34, 37, 40, 43, 47, 50, 53, 56, 60, 64, 68, 74)
STAGGERED = (
    (485, 630, SLOWER, spectrum),
    (635, 765, SWEEP, flux),
    (770, END, SWEEP, dot),
)


def shot(page: np.ndarray, frame: int) -> None:
    """The vortex, wide in the first scene, then shrinking into its box."""
    if frame >= SPECTRUM:
        return
    with Image.open(SHOTS / f"{frame:04d}.png") as image:
        start, stop = SHRINKS
        place = PAGE + smooth((frame - start) / (stop - start)) * (BOX - PAGE)
        top, left, side = (int(n) for n in np.rint(place))
        if side != image.width:
            image = image.resize((side, side), Image.Resampling.LANCZOS)
        picture = np.asarray(image.convert("RGB"), float)
    if frame < BREAKING:
        seen = smooth(min((frame + 2) / 10, (BREAKING - 1 - frame) / LEAVES))
    else:
        # The model swaps its page around the picture, which keeps turning.
        seen = smooth(min((frame - BREAKING + 1) / LEAVES, (SPECTRUM - frame) / LEAVES))
    box = page[top : top + side, left : left + side]
    box += seen * (picture - box)


def paint(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    shot(page, frame)
    for start, stop, ramp, marks in CUES:
        if opacity := smooth(min((frame - start + 1) / ramp, (stop - frame) / LEAVES)):
            typeset.stamp(page, film.still(marks()), opacity)
    if moving := loss_now(frame):
        typeset.stamp(page, typeset.layer(moving))
    for first, stop, sweep, marks in STAGGERED:
        if not first - 4 < frame < stop:
            continue
        gone = smooth((stop - frame) / LEAVES)
        for run, later in enumerate(sweep):
            # The first one fades in and the others appear at once.
            since = frame - first - later
            seen = float(since >= 0) if run else smooth(since / 8 + 0.5)
            if seen:
                typeset.stamp(page, single(marks, run), seen * gone)
    page += (1 - smooth((LAST - frame) / 20)) * (canvas.PAPER - page)
    return np.rint(page).astype(np.uint8)


@lru_cache(maxsize=20)
def single(marks, run: int) -> np.ndarray:
    return typeset.layer(marks(run))


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("cascade", reel, __doc__, SECONDS)

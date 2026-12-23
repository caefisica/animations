"""The electric potential on the spike of SARS-CoV-2 and three of its variants."""

from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import Image

from animations import film, typeset
from animations.exon_page import GREY, INK, PALE, RED, blank, finish, heading, lay
from animations.film import Frame, vertical
from animations.marks import circle, curve, rule, smooth
from animations.palette import comma
from animations.spike_data import COLORS, LIMIT, SHOTS, VARIANTS, spikes
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 900
DEBYE = 7.8  # Å, with 150 mM of salt at 298 K
NEAR = 4  # Å from the charge where both curves are 1
NAMES = dict(zip(VARIANTS, ("original", "Alfa", "Beta", "Delta"), strict=True))
TINTS = dict(zip(VARIANTS, ("#5C5C5C", "#BC352A", "#D58323", "#1F4E9E"), strict=True))
MIDDLES = dict(zip(VARIANTS, (190, 423, 656, 889), strict=True))
SCREEN = Frame(188, 997, 346, 983)
BARS = Frame(248, 923, 975, 1260)
SPREAD = Frame(189, 999, 895, 1231)
LOW, HIGH = -4, 3  # range of the histogram, kT/e


@lru_cache(maxsize=32)
def words(*lines: tuple) -> Callable[[], str]:
    return lambda: "".join(level(*line) for line in lines)


def shot(
    page: np.ndarray, variant: str, frame: int, middle: tuple[int, int], size: int, seen
) -> None:
    """The spike, `size` pixels to a side, centred on a point of the page."""
    if not seen:
        return
    with Image.open(SHOTS / variant / f"{frame:04d}.png") as image:
        small = image.convert("RGBa").resize((size, size), Image.Resampling.LANCZOS)
    whole = np.asarray(small.convert("RGBA"))
    left, top = middle[0] - size // 2, middle[1] - size // 2
    first, last = max(0, -left), min(size, 1080 - left)
    area = page[top : top + size, left + first : left + last]
    typeset.stamp(area, whole[:, first:last], seen)


def between(frame: float, start: float, stop: float) -> float:
    return smooth(min((frame - start) / 12, (stop - frame) / 8))


def opening(page: np.ndarray, frame: int) -> None:
    shot(page, "wt", frame, (540, 811), 1080, smooth((120 - frame) / 8))
    for start, line in (
        (13, (1455, 61, INK, "*El campo eléctrico de la espiga*")),
        (15, (1518, 43, RED, "del SARS-CoV-2")),
        (
            38,
            (1582, 31.6, GREY, "potencial de Poisson–Boltzmann (APBS) · Amaro Lab"),
        ),
        (
            56,
            (
                1659,
                31.6,
                PALE,
                (
                    "rojo: potencial negativo · azul: positivo · (espiga cerrada, tres "
                    "cadenas)"
                ),
            ),
        ),
    ):
        lay(page, words(line), frame, start, 120)


def scale() -> str:
    """The colours of the map and their values."""
    colors = ", ".join(f'rgb("{color}")' for color in COLORS)
    marks = [
        (
            "#place(top + left, dx: 278pt, dy: 897pt, rect(width: 525pt, height: 25pt, "
            f"stroke: none, fill: gradient.linear(space: rgb, {colors})))\n"
        ),
    ]
    for x, name in ((278, f"−{LIMIT}"), (540, "0"), (803, f"+{LIMIT}")):
        marks += [rule(x, 922, x, 930, INK, 1.6), level(954, 29, INK, name, x)]
    unit = "k_B T\\/e"
    marks.append(
        level(
            988,
            29.2,
            GREY,
            f"potencial en la superficie (${unit}$; 1 ${unit}$ = 25,7 mV)",
        )
    )
    return "".join(marks)


def reading(page: np.ndarray, frame: int) -> None:
    """What the colours mean."""
    stop = 299
    shot(page, "wt", frame, (540, 510), 690, between(frame, 123, stop))
    lay(page, title("Cómo leer el mapa"), frame, 123, stop)
    lay(page, scale, frame, 133, stop)
    for start, line in (
        (
            150,
            (
                1083,
                34.3,
                INK,
                "cada punto de la superficie lleva el potencial eléctrico que hay allí",
            ),
        ),
        (
            157,
            (
                1131,
                32.3,
                GREY,
                "\\(medido a 1,4 Å hacia fuera: el radio de una molécula de agua)",
            ),
        ),
        (179, (1203, 34.8, INK, "rojo atrae cargas positivas; azul, negativas")),
        (
            204,
            (
                1262,
                26.8,
                GREY,
                (
                    "$k_B T\\/e$: el potencial que da a una carga elemental una energía "
                    "$k_B T$ (agitación térmica)"
                ),
            ),
        ),
        (
            223,
            (
                1330,
                30.1,
                PALE,
                (
                    "72#h(0.17em)870 átomos con su carga; cálculo en una malla de "
                    "$321 times 321 times 993$ puntos"
                ),
            ),
        ),
    ):
        lay(page, words(line), frame, start, stop)


@lru_cache(maxsize=8)
def title(text: str) -> Callable[[], str]:
    return lambda: heading(text)


def on(frame: Frame, xs, ys, x_span, y_span) -> np.ndarray:
    """Points of a chart on the page."""
    across = np.interp(xs, x_span, (frame.left, frame.right))
    up = frame.base + (np.asarray(ys) - y_span[0]) * (frame.top - frame.base) / (
        y_span[1] - y_span[0]
    )
    return np.column_stack([across, up])


def screening() -> tuple[np.ndarray, np.ndarray]:
    """Potential of a charge against distance, without and with salt."""
    far = np.linspace(NEAR / 1.05, 40, 400)
    bare = NEAR / far
    salt = bare * np.exp((NEAR - far) / DEBYE)
    spans = (0, 40), (0, 1.05)
    return on(SCREEN, far, bare, *spans), on(
        SCREEN, far[salt <= 1.05], salt[salt <= 1.05], *spans
    )


def screen_axes() -> str:
    height = SCREEN.base - SCREEN.top
    return (
        film.axes(
            [(SCREEN.left + 20.225 * x, str(x)) for x in (0, 10, 20, 30, 40)],
            [(SCREEN.base - height * y / 5.25, comma(y / 5, 1)) for y in range(6)],
            frame=SCREEN,
            size=31,
            y_size=31,
        )
        + level(1057, 36, INK, "*distancia a una carga (Å)*", 592)
        + vertical((90, 664), 36, "*potencial (relativo)*")
    )


def equation(page: np.ndarray, frame: int) -> None:
    """Salt hides a charge."""
    stop = 509
    lay(page, title("La ecuación de Poisson–Boltzmann"), frame, 305, stop)
    lay(page, screen_axes, frame, 305, stop)
    lay(page, law, frame, 315, stop)
    lay(page, symbols, frame, 331, stop)
    bare, salt = screening()
    gone = smooth((stop - frame) / 8)
    marks = ""
    for line, start, color, width, dash in (
        (bare, 345, GREY, 2.4, "(9pt, 5pt)"),
        (salt, 384, RED, 3.2, '"solid"'),
    ):
        count = round(len(line) * smooth((frame - start) / 40))
        if count > 1:
            marks += curve(line[:count], color, width, dash)
    if frame > 436:  # both dots at the same distance from the charge
        at = min((frame - 436) / (stop - 436), 1) * 0.8 * (len(salt) - 1)
        size = 8 * smooth((frame - 436) / 8)
        for line, color in ((bare, GREY), (salt, RED)):
            place = [np.interp(at, range(len(line)), axis) for axis in line.T]
            marks += circle(place, size, f'fill: rgb("{color}")')
    if marks and gone:
        typeset.stamp(page, typeset.layer(marks), gone)
    lay(page, bare_name, frame, 372, stop)
    lay(page, salt_name, frame, 412, stop)
    lay(page, length, frame, 430, stop)
    lay(
        page,
        words(
            (
                1199,
                33.5,
                INK,
                (
                    "los iones del agua apantallan las cargas: más allá de unos pocos "
                    "$lambda_D$"
                ),
            ),
            (1241, 33.5, INK, "el campo de cada carga casi desaparece"),
        ),
        frame,
        445,
        stop,
    )


def law() -> str:
    return typeset.formula(
        182,
        43.7,
        RED,
        "-nabla dot [epsilon(upright(bold(r))) thin nabla phi.alt(upright(bold(r)))] + "
        "overline(kappa)^2(upright(bold(r))) thin phi.alt(upright(bold(r))) = "
        'rho_"proteína" (upright(bold(r)))',
    )


def symbols() -> str:
    return level(
        257,
        30,
        GREY,
        "$epsilon$: 4 dentro de la proteína, 78 en el agua #h(1em) "
        "$overline(kappa)^2$: los iones de la sal",
    ) + level(
        1307,
        30.5,
        PALE,
        "$lambda_D$: longitud de Debye #h(1em) $phi.alt$: potencial #h(1em) "
        "$rho$: densidad de carga fija",
    )


def bare_name() -> str:
    return level(860, 31.6, GREY, "sin sal: $prop 1\\/r$", 890)


def salt_name() -> str:
    return level(690, 33, RED, "con sal: $prop e^(-r\\/lambda_D)\\/r$", 610)


def length() -> str:
    x = SCREEN.left + 20.225 * DEBYE
    line = np.array([[x, SCREEN.top], [x, SCREEN.base]], dtype=float)
    return (
        curve(line, TINTS["delta"], 2, "(2pt, 4pt)")
        + level(466, 42, TINTS["delta"], "$lambda_D$", x + 42)
        + level(
            1125,
            45.3,
            RED,
            "$lambda_D$ = 7,8 Å #h(0.4em) con 150 mM de sal (la del suero)",
        )
    )


def charge(value: float) -> str:
    text = comma(abs(value), 2).rstrip("0").rstrip(",")
    return f"−{text}#h(0.17em)$e$"


def labels() -> str:
    full = NAMES | {"wt": "original (Wuhan)"}
    return "".join(
        level(877, 32, TINTS[name], full[name], x)
        + level(914, 33, INK, charge(spikes()[name].charge), x)
        for name, x in MIDDLES.items()
    )


def bar_axes() -> str:
    centres = zip((328, 500, 670, 840), NAMES.values(), strict=True)
    return (
        film.axes(
            [(x, name) for x, name in centres],
            [(975, "0"), (1103, "−20"), (1230, "−40")],
            frame=BARS,
            size=31,
            y_size=31,
        )
        + rule(BARS.left, BARS.top, BARS.right, BARS.top, INK, 1.2)
        + vertical((158, 1117), 34, "*carga neta (*$bold(e)$*)*")
    )


def variants(page: np.ndarray, frame: int) -> None:
    """The four spikes side by side and their charges."""
    stop = 720
    lay(page, title("Cuatro variantes"), frame, 516, stop)
    lay(
        page,
        words(
            (151, 31.5, GREY, "la misma espiga, con las mutaciones de cada variante")
        ),
        frame,
        522,
        stop,
    )
    seen = between(frame, 524, stop)
    for name, x in MIDDLES.items():
        shot(page, name, max(0, frame - 520), (x, 567), 440, seen)
    lay(page, labels, frame, 526, stop)
    lay(page, bar_axes, frame, 512, stop)
    grown = smooth((frame - 596) / 36)
    if grown and frame < stop:
        for name, x in zip(VARIANTS, (328, 500, 670, 840), strict=True):
            deep = -6.39 * spikes()[name].charge * grown
            tall = int(np.ceil(deep))
            tint = np.array([int(TINTS[name][k : k + 2], 16) for k in (1, 3, 5)])
            cover = np.clip(deep - np.arange(tall), 0, 1) * smooth((stop - frame) / 8)
            area = page[976 : 976 + tall, x - 51 : x + 51]
            area += cover[:, None, None] * (tint - area)
    lay(
        page,
        words(
            (1361, 34.6, INK, "todas son negativas, pero cada variante lo es menos:"),
            (1402, 34.6, INK, "Delta tiene 15 cargas negativas menos que la original"),
        ),
        frame,
        644,
        stop,
    )
    lay(
        page,
        words(
            (1460, 27.3, PALE, "suma de las cargas atómicas de cada estructura (.pqr)")
        ),
        frame,
        662,
        stop,
    )


@lru_cache(maxsize=1)
def spreads() -> dict[str, np.ndarray]:
    """How much of each surface has each potential, on the page."""
    edges = np.linspace(LOW, HIGH, 71)
    middles = (edges[1:] + edges[:-1]) / 2
    counts = {
        name: np.histogram(spike.volts, edges)[0] / len(spike.volts)
        for name, spike in spikes().items()
    }
    most = 1.04 * max(count.max() for count in counts.values())
    return {
        name: on(SPREAD, middles, count, (LOW, HIGH), (0, most))
        for name, count in counts.items()
    }


def middle(name: str) -> float:
    return float(np.median(spikes()[name].volts))


def spread_axes() -> str:
    unit = (SPREAD.right - SPREAD.left) / (HIGH - LOW)
    ticks = [
        (SPREAD.left + unit * (value - LOW), str(value).replace("-", "−"))
        for value in range(LOW, HIGH + 1)
    ]
    marks = [film.axes(ticks, [], frame=SPREAD, size=31)]
    for row, name in enumerate(VARIANTS):
        y = 925 + 38 * row
        marks += [
            rule(208, y, 258, y, TINTS[name], 3.2),
            level(y + 10, 29, INK, NAMES[name], 274, "left"),
        ]
    marks.append(
        level(1302, 34, INK, "*potencial en la superficie (*$bold(k_B T\\/e)$*)*", 594)
    )
    return "".join(marks)


def medians() -> str:
    unit = (SPREAD.right - SPREAD.left) / (HIGH - LOW)
    marks = []
    for name in VARIANTS:
        x = SPREAD.left + unit * (middle(name) - LOW)
        line = np.array([[x, SPREAD.top], [x, SPREAD.base]], dtype=float)
        marks.append(curve(line, TINTS[name], 1.8, "(2pt, 4pt)"))
    values = " #h(0.7em) ".join(
        f"{NAMES[name]}: {comma(middle(name), 2).replace('-', '−')}"
        for name in VARIANTS
    )
    return "".join(marks) + level(1351, 31.9, INK, f"mediana: #h(0.3em) {values}")


def surface(page: np.ndarray, frame: int) -> None:
    """The potential over the whole surface of each variant."""
    shot(page, "wt", frame, (540, 510), 690, smooth((frame - 724) / 12))
    lay(page, title("El potencial en la superficie"), frame, 733)
    lay(page, spread_axes, frame, 738)
    drawn = round(70 * smooth((frame - 748) / 40))
    if drawn > 1:
        marks = "".join(
            curve(line[:drawn], TINTS[name], 2.6) for name, line in spreads().items()
        )
        typeset.stamp(page, typeset.layer(marks), 1)
    lay(page, medians, frame, 790)
    for start, lines in (
        (
            818,
            (
                (
                    1405,
                    34.4,
                    RED,
                    "el corrimiento hacia lo positivo acompaña a la carga neta",
                ),
            ),
        ),
        (
            838,
            (
                (
                    1456,
                    31.6,
                    INK,
                    (
                        "el receptor ACE2 y el heparán sulfato de la célula tienen carga "
                        "negativa:"
                    ),
                ),
                (1494, 31.6, INK, "una espiga menos negativa los repele menos"),
            ),
        ),
        (
            860,
            (
                (
                    1548,
                    27.2,
                    PALE,
                    "Kim, Kearns, Rosenfeld et al. (GlycoGrip); mapas de Amaro Lab",
                ),
            ),
        ),
    ):
        lay(page, words(*lines), frame, start)


def paint(frame: int) -> np.ndarray:
    page = blank()
    for start, stop, scene in (
        (0, 120, opening),
        (120, 300, reading),
        (300, 510, equation),
        (510, 722, variants),
        (722, FRAMES, surface),
    ):
        if start <= frame < stop:
            scene(page, frame)
    return finish(page, frame, FRAMES)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("spike", reel, __doc__, FRAMES / FPS)

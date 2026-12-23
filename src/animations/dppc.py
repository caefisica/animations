"""Render the melting membrane reel: `python -m animations.dppc [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from animations import canvas, film, typeset
from animations.dppc_data import ROOM, SHOTS, WHOLE, ways
from animations.dppc_sim import COLD, HOT, LIPIDS, RAMP, SETTLE, SIDE, WATERS
from animations.film import INK, Frame, axes
from animations.marks import curve, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

FRAMES = 900
FOLDER = Path("media/dppc-shots")
PHASES, AREA, HEAT, ENDS = WHOLE, 301, 511, 722  # frames where the scenes start
FADE, LEAVE = 12, 9  # frames a mark takes to come, and a scene to go
RED, BLUE = "#A93226", "#1F4E9E"
SOFT, PALE = "#6E6E6E", "#9A9A9A"
CHART = Frame(186, 996, 234, 981)
TITLE, UNDER = 86, 153  # baselines


def coming(frame: float, start: float, stop: float) -> float:
    """Opacity of a mark that comes at `start` and goes with its scene."""
    return smooth(min((frame - start) / FADE, (stop - frame) / LEAVE))


# The three scenes with the membrane.


def shot(name: str, frame: int, side: int) -> np.ndarray:
    """One render of Blender, `side` pixels wide."""
    frame = min(max(frame, 0), SHOTS[name] - 1)
    with Image.open(FOLDER / name / f"{frame:04d}.png") as image:
        small = image.convert("RGBa").resize((side, side), Image.Resampling.LANCZOS)
        return np.asarray(small.convert("RGBA"))


def lay(page: np.ndarray, picture: np.ndarray, left: int, top: int, opacity) -> None:
    side = len(picture)
    typeset.stamp(page[top : top + side, left : left + side], picture, opacity)


def pictures(page: np.ndarray, frame: int) -> None:
    if frame < PHASES:
        opacity = smooth(min((frame + 4) / FADE, (PHASES - 1 - frame) / LEAVE))
        lay(page, shot("warm", frame, 1080), 0, 272, opacity)
    elif frame < AREA:
        opacity = coming(frame, PHASES + 8, AREA - 1)
        lay(page, shot("warm", frame, 696), 192, 169, opacity)
    elif frame >= ENDS:
        opacity = coming(frame, ENDS + 12, FRAMES - 1)
        for left, name in ((43, "gel"), (549, "fluid")):
            side = round(486 * ROOM)
            more = (side - 486) // 2
            picture = shot(name, frame - ENDS, side)
            lay(page, picture, left - more, 272 - more, opacity)


# The charts.


def across(kelvin):
    share = (np.asarray(kelvin, float) - COLD + 2.5) / (HOT - COLD + 5)
    return CHART.left + share * (CHART.right - CHART.left)


def scale(low: float, high: float):
    """The height on the page of the values of a chart."""
    return lambda value: (
        CHART.base - (np.asarray(value) - low) / (high - low) * (CHART.base - CHART.top)
    )


AREAS, HEATS = scale(0.45, 0.65), scale(0.9, 4.1)


def frame_of(ticks, height, digits: int, name: str, legend: Sequence[str]) -> str:
    """Axes, and the two names with their colours in the order given."""
    marks = [
        axes(
            [(float(across(k)), str(k)) for k in range(COLD, HOT + 1, 10)],
            [(float(height(tick)), comma(tick, digits)) for tick in ticks],
            "temperatura (K)",
            name,
            title_at=(62, 608),
            frame=CHART,
            size=31,
            y_size=31,
        )
    ]
    for row, word in enumerate(legend):
        y = 272 + 44 * row
        color = BLUE if word == "enfriando" else RED
        marks.append(rule(209, y, 267, y, color, 4))
        marks.append(level(y + 11, 33, INK, word, x=287, align="left"))
    return "".join(marks)


def grown(x: np.ndarray, y: np.ndarray, share: float, color: str, back: bool) -> str:
    """A curve drawn up to `share` of its length, from the right if `back`."""
    if share <= 0:
        return ""
    points = np.column_stack([x, y])[:: -1 if back else 1]
    end = share * (len(points) - 1)
    whole = int(end)
    if whole < len(points) - 1:
        tip = points[whole] + (end - whole) * (points[whole + 1] - points[whole])
        points = np.vstack([points[: whole + 1], tip])
    return curve(points, color, 4)


def drawn(frame: int, start: int) -> float:
    """Share of the curves of a page. They slow down and end as the page goes."""
    left = 1 - (frame - start - 22) / 168
    return 1 - min(max(left, 0), 1) ** 2


def lines(frame: int) -> str:
    cooling, heating = ways()
    if AREA <= frame < HEAT:
        share = drawn(frame, AREA)
        kinds = ((cooling, BLUE, True), (heating, RED, False))
        return "".join(
            grown(across(way.kelvin), AREAS(way.area), share, color, back)
            for way, color, back in kinds
        )
    if HEAT <= frame < ENDS:
        share = drawn(frame, HEAT)
        return "".join(
            grown(across(way.heat_kelvin), HEATS(way.heat), share, color, False)
            for way, color in ((cooling, BLUE), (heating, RED))
        )
    return ""


# The words. Each cue is (first frame, last frame, marks).


def ends() -> tuple[float, float]:
    """Area per lipid of the fluid and of the gel, over the last 2 K of each."""
    both = ways()
    return (
        float(np.mean([way.area[-3:] for way in both])),
        float(np.mean([way.area[:3] for way in both])),
    )


def pair(left: str, right: str, y: float, size: float = 42) -> str:
    return level(y, size, RED, f"{left} #h(56pt) {right}")


def melting_cues() -> list[tuple]:
    first, second = PHASES - 1, AREA - 1
    legend = (
        "azul: colina #h(24pt) naranja: fosfato #h(24pt) "
        "gris: colas de ácido graso (el agua no se dibuja)"
    )
    speed = f"{HOT - COLD} K en {RAMP:.0f} ns por tramo: unas $10^10$ veces"
    return [
        (10, first, level(1456, 70, INK, "*La membrana se derrite*")),
        (16, first, level(1522, 44, RED, "transición de fase de una bicapa de DPPC")),
        (
            38,
            first,
            level(1582, 32, SOFT, "dinámica molecular de grano grueso (Martini 3)"),
        ),
        (56, first, level(1658, 29, SOFT, legend)),
        (125, second, level(TITLE, 53, INK, "Dos fases de la misma membrana")),
        (136, second, formula(951, 62, RED, "A = (L_x thin L_y) / N")),
        (
            144,
            second,
            level(
                1067,
                32,
                SOFT,
                "área por lípido: la caja dividida entre los $N$ lípidos de una monocapa",
            ),
        ),
        (
            166,
            second,
            level(1144, 34, INK, "en frío, las colas se ordenan y se empaquetan (gel)"),
        ),
        (
            176,
            second,
            level(1188, 34, INK, "en caliente, se desordenan y se mueven (fluido)"),
        ),
        (
            204,
            second,
            level(
                1268,
                33,
                SOFT,
                f"simulación a presión constante: de {HOT} a {COLD} K y de vuelta a {HOT} K",
            ),
        ),
        (
            222,
            second,
            level(1319, 32, PALE, f"{speed} más rápido que en el laboratorio"),
        ),
    ]


def chart_cues() -> list[tuple]:
    first, second = HEAT - 1, ENDS - 1
    cooling, heating = ways()
    fluid, gel = (f"{comma(area, 3)} nm#super[2]" for area in ends())
    area = frame_of(
        np.arange(0.45, 0.651, 0.025),
        AREAS,
        3,
        "área por lípido (nm#super[2])",
        ("enfriando", "calentando"),
    )
    heat = frame_of(
        np.arange(1, 4.01, 0.5),
        HEATS,
        1,
        "$bold(C_p)$ (kJ mol#super[−1] K#super[−1])",
        ("calentando", "enfriando"),
    )
    ramp = f"rampa de {HOT - COLD} K en {RAMP:.0f} ns, en cada sentido"
    peaks = [f"{round(way.peak)} K" for way in (heating, cooling)]
    return [
        (AREA + 3, first, level(TITLE, 53, INK, "El área por lípido") + area),
        (
            AREA + 9,
            first,
            level(
                UNDER,
                32,
                SOFT,
                f"área de la caja dividida entre los {SIDE**2} lípidos de cada monocapa",
            ),
        ),
        (AREA + 20, first, level(1248, 30, PALE, ramp)),
        (436, first, pair(f"fluido: {fluid}", f"gel: {gel}", 1130)),
        (
            454,
            first,
            level(
                1190,
                32,
                INK,
                "al ordenarse, las colas se estiran y se juntan: cada lípido ocupa menos",
            ),
        ),
        (
            HEAT + 3,
            second,
            level(TITLE, 53, INK, "El pico de capacidad calorífica") + heat,
        ),
        (
            HEAT + 9,
            second,
            level(
                UNDER,
                32,
                SOFT,
                "$C_p = dif H \\/ dif T$ de la simulación, por mol de lípido (incluye el agua)",
            ),
        ),
        (
            632,
            second,
            pair(f"pico al calentar: {peaks[0]}", f"al enfriar: {peaks[1]}", 1130),
        ),
        (
            645,
            second,
            level(1186, 33, SOFT, "la transición del modelo queda entre los dos picos"),
        ),
        (
            658,
            second,
            level(
                1243,
                31,
                SOFT,
                f"subir y bajar no coinciden (histéresis): en {RAMP:.0f} ns las colas",
            )
            + level(
                1286,
                31,
                SOFT,
                "no alcanzan a reordenarse al ritmo que cambia la temperatura",
            ),
        ),
    ]


def end_cues() -> list[tuple]:
    last = FRAMES - 1
    total = 2 * RAMP + SETTLE
    names = level(797, 42, BLUE, f"gel, {COLD} K", x=286) + level(
        797, 42, RED, f"fluido, {HOT} K", x=792
    )
    size = f"{LIPIDS} lípidos y {WATERS} perlas de agua (4 moléculas cada una); {total:.0f} ns"
    return [
        (ENDS + 3, last, level(TITLE, 53, INK, "Gel y fluido")),
        (ENDS + 14, last, names),
        (
            782,
            last,
            level(
                916,
                34,
                INK,
                "gel: colas estiradas y empaquetadas, la bicapa más gruesa",
            ),
        ),
        (
            791,
            last,
            level(
                961,
                34,
                INK,
                "fluido: colas desordenadas, los lípidos se mueven libres en el plano",
            ),
        ),
        (
            812,
            last,
            level(
                1044,
                38,
                RED,
                "las células ajustan sus lípidos para seguir en fase fluida",
            ),
        ),
        (831, last, level(1119, 31, PALE, size)),
    ]


@lru_cache(maxsize=1)
def cues() -> tuple[tuple, ...]:
    return *melting_cues(), *chart_cues(), *end_cues()


def paint(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    pictures(page, frame)
    for start, stop, marks in cues():
        if start < frame < stop:
            typeset.stamp(page, film.still(marks), coming(frame, start, stop))
    if marks := lines(frame):
        stop = HEAT - 1 if frame < HEAT else ENDS - 1
        typeset.stamp(page, typeset.layer(marks), coming(frame, 0, stop))
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [paint(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


def main() -> None:
    film.command("dppc", reel, __doc__, FRAMES / FPS)


if __name__ == "__main__":
    main()

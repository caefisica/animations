"""Render the reel on what a network learns: `python -m animations.learner`.

The reel is one tall drawing, the world, and a camera that travels over it.
Each stop is drawn in the page pixels of the camera at rest there.
"""

import itertools
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from animations import film, typeset
from animations import learner_charts as charts
from animations import learner_data as data
from animations.canvas import PAPER
from animations.marks import circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.typeset import level
from animations.video import paint_all

FRAMES = 7020
SHOTS = Path("media/learner/shots")
INK, NOTE, LINE = "#111111", "#6E6E6E", "#8E8E8E"
RED, GREEN, OCHRE, BLUE = "#B5352A", "#1F7A50", "#A67A1E", "#234F9C"
WIDTH = 8.5  # of the lines between stops, in the world
THIN = "#h(0.17em)"
BAND = 1492, 1792  # page rows kept clear for the captions
LEAVES = 12  # frames a caption takes to come or go
UPPER, LOWER = (1591, 47.7), (1704, 41)  # baseline and size of the two lines
TITLE, LONGEST = (
    52.6,
    48,
)  # size of a title in the world, and of the longest on the page
LARGER = {
    1.048: (
        "Dentro", "Esto es con", "Hacen", "Hay dos", "Puesta", "Ahora le", "Cuatro", "Pero aquí",
        "Esa disc", "Queda ir",
    ),
    1.1: ("La red contesta", "Donde había", "¿Y no", "¿Se puede"),
}  # fmt: skip
ROOM = 1013  # page pixels a caption may fill


class Stop(NamedTuple):
    """Where the camera rests, what it finds there, and the lines around it."""

    x: float  # world
    y: float
    wide: float  # world units in a page pixel
    title: str = ""
    title_y: float = 0
    size: float = 0
    bits: tuple[tuple[float, float], ...] = ()  # pieces of the line, in page rows
    leaves: float = 0  # the page row at which the line goes on


STOPS = {
    "opening": Stop(0, 0, 1, leaves=1215),
    "what": Stop(0, 1717, 1.122, "QUÉ ES UNA RED NEURONAL", 380, 43.2, ((393, 427), (1212, 1247)), 1290),
    "tools": Stop(0, 3280, 1.066, "CON QUÉ ESTÁ HECHO ESTO", 451, 44.9, ((464, 498),), 1215),
    "shapes": Stop(2, 5189, 0.816, "HACEN FALTA EJEMPLOS DE SUS FORMAS", 422, 48, ((437, 503), (1130, 1190)), 1257),
    "walk": Stop(-389, 6526, 0.749, "A#h(1.05em)la dejo moverse", 289, 70.4, ((308, 368),), 1400),
    "sweep": Stop(398, 6526, 0.749, "B#h(1.05em)barro el mapa entero", 289, 70.4, ((308, 368),), 1400),
    "height": Stop(548, 7775, 0.85, "LA ENERGÍA ES LA ALTURA", 363, 62.1, ((382, 427),), 1324),
    "learns": Stop(-383, 7769, 0.811, "LA RED APRENDE", 446, 65, ((464, 522),), 1235),
    "asked": Stop(-383, 8822, 0.873, "SE LE PREGUNTA", 420, 60.5, ((438, 490), (1150, 1198)), 1262),
    "grade": Stop(-384, 9990, 0.707, "LA NOTA", 259, 74.4, ((281, 346), (1293, 1350)), 1430),
    "exam": Stop(7, 11296, 0.745, "EL EXAMEN DE VERDAD", 259, 70.8, ((281, 346), (1293, 1350)), 1423),
    "inside": Stop(-383, 12626, 1.462, "donde SÍ pasó", 565, 36, ((576, 600),)),
    "outside": Stop(397, 12626, 1.462, "donde NUNCA pasó", 565, 36, ((576, 600),), 1100),
    "case": Stop(396.5, 13733, 0.665, "ESTA FORMA", 256, 78.6, ((278, 349),), 1440),
    "cut": Stop(397, 14970, 0.918, "EL PAISAJE, ABIERTO EN CANAL", 437, 57.2, ((453, 498),), 1290),
    "wall": Stop(397, 16160, 0.805, "LA PARED DE AL LADO", 446, 65.2, ((465, 522), (1130, 1170)), 1235),
    "one": Stop(-378, 16931, 1.531, "UNA sola", 959, 33.7, ((969, 997),)),
    "five": Stop(396, 17394, 0.663, "CINCO a la vez", 254, 78.3, ((277, 346),), 1435),
    "warns": Stop(396, 18576, 0.663, "Y EL AVISO FUNCIONA", 254, 78.8, ((277, 346), (1293, 1355)), 1435),
    "pendulum": Stop(-379, 19814, 0.794, "copiar lo del péndulo", 408, 65.8, ((427, 484),)),
    "teach": Stop(398, 19796, 0.664, "enseñarle donde duda", 254, 78.6, ((277, 346),), 1440),
    "after": Stop(398, 20980, 0.664, "Y EL FALLO, A LA MITAD", 254, 75.7, ((277, 346),)),
}  # fmt: skip
# Pairs of stops with a line between them, and the height at which it turns.
JOINS = (
    ("opening", "what", 0),
    ("what", "tools", 0),
    ("tools", "shapes", 0),
    ("shapes", "walk", 5877),
    ("shapes", "sweep", 5877),
    ("sweep", "height", 7116),
    ("walk", "learns", 0),
    ("learns", "asked", 0),
    ("asked", "grade", 0),
    ("grade", "exam", 10633),
    ("height", "exam", 10633),
    ("exam", "inside", 11895),
    ("exam", "outside", 11895),
    ("outside", "case", 0),
    ("case", "cut", 0),
    ("cut", "wall", 0),
    ("wall", "one", 16784),
    ("wall", "five", 16784),
    ("five", "warns", 0),
    ("warns", "pendulum", 19228),
    ("warns", "teach", 19228),
    ("teach", "after", 0),
)
# First and last frame of each move, and the pose (x, y, width) it ends in.
MOVES = (
    (29, 89, *STOPS["opening"][:3]),
    (361, 481, *STOPS["what"][:3]),
    (1201, 1307, *STOPS["tools"][:3]),
    (1561, 1652, *STOPS["shapes"][:3]),
    (1787, 1877, 5, 6006, 1.526),
    (1966, 2042, *STOPS["walk"][:3]),
    (2236, 2327, *STOPS["sweep"][:3]),
    (2461, 2551, *STOPS["height"][:3]),
    (2791, 2881, -383, 7353, 1.134),
    (2881, 2971, *STOPS["learns"][:3]),
    (3181, 3272, *STOPS["asked"][:3]),
    (3481, 3572, *STOPS["grade"][:3]),
    (3751, 3841, 7, 10903, 1.41),
    (3932, 4022, *STOPS["exam"][:3]),
    (4201, 4291, 7, 12626, 1.462),
    (4457, 4547, *STOPS["case"][:3]),
    (4711, 4802, *STOPS["cut"][:3]),
    (5191, 5282, *STOPS["wall"][:3]),
    (5446, 5536, 46.5, 16931, 1.531),
    (5611, 5687, *STOPS["five"][:3]),
    (5821, 5897, *STOPS["warns"][:3]),
    (6031, 6121, -18, 19310, 1.512),
    (6196, 6257, *STOPS["pendulum"][:3]),
    (6391, 6467, *STOPS["teach"][:3]),
    (6601, 6677, *STOPS["after"][:3]),
)
# The frame at which the camera leaves for a stop, and the stop first shows.
SINCE = {
    "opening": 0, "what": 361, "tools": 1201, "shapes": 1561, "walk": 1787, "sweep": 1787,
    "height": 2461, "learns": 2791, "asked": 3181, "grade": 3481, "exam": 3751, "inside": 4201,
    "outside": 4201, "case": 4457, "cut": 4711, "wall": 5191, "one": 5446, "five": 5446,
    "warns": 5821, "pendulum": 6031, "teach": 6031, "after": 6601,
}  # fmt: skip
# The climb back over the whole page, a pose every few frames.
CLIMB = (
    (6807, *STOPS["after"][:3]), (6811, 396, 20960, 0.665), (6816, 374, 20392, 0.69),
    (6821, 325, 19147, 0.794), (6826, 261, 17482, 0.907), (6831, 185, 15690, 1.11),
    (6836, 122, 13911, 1.286), (6841, 56, 12511, 1.5), (6846, 23, 11597, 1.64),
    (6851, 2, 11366, 1.71), (6856, -88, 10548, 1.75), (6861, -229, 9334, 1.8),
    (6866, -320, 8287, 1.86), (6871, -343, 7925, 1.88), (6876, -338, 7075, 1.8),
    (6881, -273, 5369, 1.59), (6886, -153, 3463, 1.23), (6891, -77, 1682, 1.1),
    (6896, -18, 386, 1.01), (6900, *STOPS["opening"][:3]),
)  # fmt: skip

LOSS = 209, 892, 956, 1167  # left, right, top, base of its chart
TRAINING = (1004, 1181), (3003, 3168)
# When each bond turns once, φ first and then ψ, at a steady speed.
TURNS = ((511, 735, 959), (959, 1183, 1407), (1591, 1782, 1957))
FIRST_SHAPE = -62.0, 75.0
DRAWN = 3868, 3896  # the last scatter chart comes in
OUT = 4136, 4201  # the scatter chart opens to the whole range
QUESTIONS = (
    (3288, 3306, 3335),
    (3340, 3353, 3381),
    (3386, 3397, 3428),
    (3433, 3446, 3468),
)
CARDS = (
    (85, 569, OCHRE, 1333, "OpenMM", "mueve los átomos uno a uno", "20 nanosegundos: diez millones de pasos"),
    (562, 569, GREEN, 1389, "AMBER99SB-ILDN", "el modelo de la física", "muelles, ángulos y cargas eléctricas"),
    (85, 921, BLUE, 1444, "PyTorch", "aquí se construye la máquina", f"y se entrena con 200{THIN}000 formas"),
    (562, 921, RED, 1499, "Blender y Typst", "aquí se dibuja lo que ves", "la altura del relieve es el dato"),
)  # fmt: skip


def came(frame: float, start: float, stop: float) -> float:
    return smooth((frame - start) / (stop - start))


@lru_cache(maxsize=1)
def track() -> np.ndarray:
    """The pose of the camera in every frame, as (x, y, log width)."""
    poses = np.empty((FRAMES, 3))
    last = np.array([0, 0, -np.log(0.8294)])
    poses[:] = last
    for start, stop, x, y, wide in MOVES:
        start, stop = start - 1, stop - 1
        there = np.array([x, y, np.log(wide)])
        part = np.clip((np.arange(start, FRAMES) - start) / (stop - start), 0, 1)
        part = (part * part * (3 - 2 * part))[:, None]
        poses[start:] = last + part * (there - last)
        last = there
    keys = np.array([(f, x, y, np.log(wide)) for f, x, y, wide in CLIMB])
    whole = np.arange(6780, FRAMES)
    weight = np.hanning(9)
    weight /= weight.sum()
    for k in range(3):
        plain = np.interp(np.arange(6776, FRAMES + 4), keys[:, 0], keys[:, k + 1])
        poses[whole, k] = np.convolve(plain, weight, "valid")
    return poses


class View(NamedTuple):
    """How the page pixels of a stop land on the page the camera sees."""

    left: float
    top: float
    scale: float

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.left + self.scale * x, self.top + self.scale * y

    def box(self, x0, y0, x1, y1) -> tuple[float, float, float, float]:
        return *self.at(x0, y0), *self.at(x1, y1)


def view(frame: int, stop: Stop) -> View:
    x, y, wide = track()[frame]
    wide = np.exp(wide)
    scale = stop.wide / wide
    return View(
        540 + (stop.x - x) / wide - 540 * scale,
        960 + (stop.y - y) / wide - 960 * scale,
        scale,
    )


def number(value: float, digits: int = 1) -> str:
    return comma(float(value), digits)


def text(y, size, color, body, x=540.0, seen=1.0, align="center") -> str:
    return level(y, size, faded(color, seen), body, x, align) if seen > 0 else ""


def frame_of(x0, y0, x1, y1, width: float, seen: float = 1) -> str:
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0 - width / 2)]
    return curve(np.array(corners), faded(LINE, seen), width)


def chart_frame(seen: float = 1) -> str:
    outer, inner = (66, 346, 1016, 1293, 5), (80, 360, 1002, 1279, 3)
    return frame_of(*outer, seen) + frame_of(*inner, seen)


def disc(at, radius: float, color: str, seen: float = 1) -> str:
    return circle(np.array(at), radius, f'fill: rgb("{faded(color, seen)}")')


def pointer(x0: float, x1: float, y: float, seen: float) -> str:
    if seen <= 0:
        return ""
    head = np.array([(x1 - 8, y - 8), (x1, y), (x1 - 8, y + 8)])
    color = faded("#777777", seen)
    return rule(x0, y, x1, y, color, 1.6) + curve(head, color, 1.6)


def network(frame, columns, rows, last, radius, dots=1.0, links=1.0) -> str:
    """The layers of the network. The links flicker while it trains."""
    *many, end = columns
    counts = (rows, 6, 6, 6)
    layers = [
        [(x, y) for y in np.linspace(last[0], last[1], count)]
        for x, count in zip(many, counts, strict=True)
    ]
    layers.append([(end, last[2])])
    ends = [
        (a, b) for near, far in itertools.pairwise(layers) for a in near for b in far
    ]
    stirred = max(
        smooth(min((frame - start) / 12, (stop - frame) / 12))
        for start, stop in TRAINING
    )
    waves = np.random.default_rng(5).uniform(0, 2 * np.pi, (2, len(ends)))
    pulse = np.sin(waves[0] + frame * (0.16 + 0.03 * waves[1])) ** 6
    marks = []
    if links > 0:
        for (a, b), beat in zip(ends, pulse, strict=True):
            strength = links * (0.24 + 0.5 * stirred * beat)
            marks.append(rule(*a, *b, faded("#222222", strength), radius / 9))
    if dots > 0:
        marks += [disc(at, radius, INK, dots) for layer in layers for at in layer]
    return "".join(marks)


def bend(frame: int) -> tuple[tuple[float, float], tuple[str, str]]:
    """The angles of the molecule in the first stops, and its lit bond."""
    start, middle, stop = next((k for k in TURNS if frame < k[2]), TURNS[-1])
    phi, psi = FIRST_SHAPE
    phi += 360 * np.clip((frame - start) / (middle - start), 0, 1)
    psi += 360 * np.clip((frame - middle) / (stop - middle), 0, 1)
    lit = ("ALA.CA", "ALA.C") if middle <= frame < stop else ("ALA.N", "ALA.CA")
    return ((phi + 180) % 360 - 180, (psi + 180) % 360 - 180), lit


# What each stop shows: its pictures and its words


def opening_words(frame: int) -> str:
    if frame < 600:
        first, third, asks = (
            came(frame, *k) for k in ((28, 66), (128, 154), (224, 256))
        )
        return (
            text(541, 55, INK, "Le hemos enseñado física", seen=first)
            + text(671, 55, INK, "a una red neuronal.", seen=first)
            + text(826, 41, NOTE, "Y le hemos puesto nota: muy buena.", seen=third)
            + text(1016, 56, RED, "*¿De verdad está aprendiendo,*", seen=asks)
            + text(
                1151, 45, RED, "*o confundimos una buena nota con aprender?*", seen=asks
            )
        )
    first, second = came(frame, 6912, 6942), came(frame, 6955, 6982)
    return (
        text(572, 55, INK, "No estaba aprendiendo física:", seen=first)
        + text(702, 55, INK, "estaba copiando lo que vio.", seen=first)
        + text(873, 41, NOTE, "Y donde no vio nada se lo inventó,", seen=second)
        + text(994, 41, NOTE, "con la misma seguridad.", seen=second)
    )


def loss_marks(frame: int) -> str:
    axes = came(frame, 972, 1004)
    if axes <= 0:
        return ""
    left, right, top, base = LOSS
    color = faded(LINE, axes)
    corners = np.array([(left, top), (left, base), (right, base)])
    marks = (
        curve(corners, color, 3)
        + text(1070, 20.6, NOTE, "lo que falla", 197, axes, "right")
        + text(1205, 21.3, NOTE, "ajustes", 550, axes)
    )
    misses = data.answers()["misses"][data.ONE]
    share = np.clip((frame - TRAINING[0][0]) / np.ptp(TRAINING[0]), 0, 1)
    if share <= 0:
        return marks
    whole = np.arange(len(misses))
    now = share * whole[-1]
    steps = np.append(whole[whole < now], now)
    levels = np.interp(steps, whole, misses)
    line = np.column_stack(
        [
            left + (right - left) * steps / whole[-1],
            base - 14 - (base - 14 - top) * levels / misses[0],
        ]
    )
    x, y = line[-1]
    marks += curve(line, RED, 4.5) + disc((x, y), 6, RED)
    digits = 1 if levels[-1] > 1 else 2
    return marks + text(
        y + 11, 32, RED, f"*{number(levels[-1], digits)}*", x + 13, align="left"
    )


def what_words(frame: int) -> str:
    molecule, numbers, dots, links, answer, dials = (
        came(frame, *k)
        for k in (
            (498, 526),
            (577, 604),
            (649, 676),
            (703, 736),
            (775, 802),
            (883, 912),
        )
    )
    return (
        text(781, 19.8, NOTE, "dipéptido de alanina", 149, molecule)
        + text(835, 21.4, INK, "*22 átomos*", 149, molecule)
        + pointer(249, 285, 643, numbers)
        + text(607, 25.8, INK, "*231 números*", 375, numbers)
        + text(679, 18.3, NOTE, "la distancia entre", 375, numbers)
        + text(728, 18.3, NOTE, "cada par de átomos", 375, numbers)
        + network(frame, (515, 575, 635, 695, 752), 8, (524, 762, 643), 7, dots, links)
        + pointer(762, 800, 643, answer)
        + text(607, 25.9, INK, "*UN número*", 918, answer)
        + text(679, 18.3, NOTE, "lo que cuesta", 918, answer)
        + text(728, 18.3, NOTE, "doblarla así", 918, answer)
        + text(482, 22.8, OCHRE, f"*62{THIN}849 perillas*", 634, dials)
        + loss_marks(frame)
        + text(1279, 31.9, NOTE, "ni una ecuación de física dentro: solo ejemplos")
    )


def what_pictures(page, at: View, frame: int) -> None:
    shape, lit = bend(frame)
    seen = came(frame, 498, 526)
    charts.molecule(page, shape, at.at(146, 603), 22.7 * at.scale, lit, seen)


def tools_words(frame: int) -> str:
    marks = []
    for x, y, color, start, name, does, how in CARDS:
        seen = came(frame, start, start + 19)
        if seen <= 0:
            continue
        marks += [
            rule(x, y, x, y + 244, faded(color, seen), 10),
            text(y + 64, 34.4, INK, f"*{name}*", x + 26, seen, "left"),
            text(y + 140, 24.6, NOTE, does, x + 26, seen, "left"),
            text(y + 209, 18.6, "#A0A0A0", how, x + 26, seen, "left"),
        ]
    return "".join(marks)


def shapes_words(frame: int) -> str:
    return text(1239, 48.4, NOTE, "y hay dos maneras de conseguirlos")


def shapes_pictures(page, at: View, frame: int) -> None:
    shape, lit = bend(frame)
    charts.molecule(page, shape, at.at(508, 746), 93 * at.scale, lit)


def walk_words(frame: int) -> str:
    return frame_of(90, 368, 990, 1268, 4.7) + text(
        1379, 52.8, NOTE, f"200{THIN}000 formas"
    )


def walk_pictures(page, at: View, frame: int) -> None:
    last = len(data.turns())
    entered = round(last * came(frame, 1810, 1885) ** 3)
    dots = round(0.3 * entered + 0.7 * last * came(frame, 2050, 2104))
    charts.lay(page, charts.walked_map(entered, dots), at.box(90, 368, 990, 1268))


def grid_of_points() -> str:
    """The 5184 points at which the energy is worked out."""
    return (
        "#place(top + left, dx: 90pt, dy: 368pt, rect(width: 900pt, height: 900pt, "
        "fill: tiling(size: (12.5pt, 12.5pt), place(top + left, dx: 4.3pt, dy: 4.3pt, "
        f'circle(radius: 1.9pt, fill: rgb("{INK}"))))))\n'
    )


def sweep_words(frame: int) -> str:
    return (
        (grid_of_points() if frame < 2369 else "")
        + frame_of(90, 368, 990, 1268, 4.7)
        + text(1379, 52.8, NOTE, "5184 formas")
    )


def sweep_pictures(page, at: View, frame: int) -> None:
    seen = came(frame, 2369, 2412)
    charts.lay(page, charts.height_map(), at.box(90, 368, 990, 1268), seen)


@lru_cache(maxsize=2)
def relief(shot: int) -> Image.Image:
    ink = np.array(Image.open(SHOTS / f"{shot:04d}.png").convert("RGBA"))
    # What is nearly black is the shadow on the floor, too dark for the page.
    shade = ink[..., :3].sum(-1, dtype=int) < 40
    ink[..., 3] = np.where(shade, 0.3 * ink[..., 3], ink[..., 3])
    return Image.fromarray(ink)


def height_words(frame: int) -> str:
    top = number(data.truth().max(), 0)
    return text(1307, 46.1, NOTE, f"de 0 a {top} kJ/mol")


def height_pictures(page, at: View, frame: int) -> None:
    shot = int(np.clip(frame, 2500, 2800))
    charts.lay(page, relief(shot), at.box(36, 490, 1044, 1242))


def learns_words(frame: int) -> str:
    return network(frame, (145, 346, 540, 732, 935), 9, (584, 1051, 818), 12) + text(
        1217, 48.1, NOTE, "y solo ve lo de la rama A"
    )


def asked_words(frame: int) -> str:
    marks = [text(1244, 44.7, NOTE, "formas del montón con el que aprendió")]
    first, last = QUESTIONS[0][0], QUESTIONS[-1][-1]
    labels = min(came(frame, first, first + 12), 1 - came(frame, last, last + 12))
    marks += [
        text(693, 31.1, NOTE, "lo que cuesta de verdad", 776, labels),
        text(918, 31.1, NOTE, "lo que contesta la máquina", 776, labels),
        text(
            835,
            107,
            GREEN,
            "*cuatro de cuatro*",
            seen=came(frame, last + 12, last + 26),
        ),
    ]
    for (start, answered, stop), (_, cost, answer) in zip(
        QUESTIONS, data.samples(), strict=True
    ):
        gone = 1 - came(frame, stop, stop + 6)
        cost_seen = min(came(frame, start, start + 8), gone)
        answer_seen = min(came(frame, answered, answered + 10), gone)
        marks += [
            text(797, 77.8, INK, f"*{number(cost)}*", 776, cost_seen),
            text(1023, 77.8, GREEN, f"*{number(answer)}*", 776, answer_seen),
        ]
    return "".join(marks)


def asked_pictures(page, at: View, frame: int) -> None:
    last = QUESTIONS[-1][-1]
    seen = 1 - came(frame, last, last + 12)
    if seen <= 0:
        return
    turns = [data.turns()[int(shape)] for shape, *_ in data.samples()]
    now = turns[0]
    for (*_, stop), there in zip(QUESTIONS[:-1], turns[1:], strict=True):
        now = charts.between(now, there, (frame - stop) / 8)
    charts.molecule(page, now, at.at(294, 772), 56 * at.scale, (), seen)


def grade_words(frame: int) -> str:
    top = number(data.truth().max(), 0)
    note = f"falla por {number(data.grade(), 2)} de {top}"
    return chart_frame() + text(1409, 54.9, NOTE, note)


def grade_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.grade_chart(), at.box(80, 360, 1002, 1279))


def exam_reach(frame: int) -> float:
    part = np.clip((frame - OUT[0]) / (OUT[1] - OUT[0]), 0, 1)
    return float(charts.SHORT * (charts.WHOLE / charts.SHORT) ** (1 - (1 - part) ** 2))


def exam_words(frame: int) -> str:
    well = data.lost_well()
    x = 80 + 922 * data.truth()[well] / charts.WHOLE
    y = 1279 - 919 * data.exam()[well] / charts.WHOLE
    seen = came(frame, OUT[1], OUT[1] + 14)
    ring = (
        circle(np.array([x, y]), 17, f'stroke: 4pt + rgb("{faded(RED, seen)}")')
        if seen > 0
        else ""
    )
    return (
        chart_frame(came(frame, *DRAWN))
        + ring
        + text(1402, 52, NOTE, "las 5184, con la verdad al lado")
    )


def exam_pictures(page, at: View, frame: int) -> None:
    chart = charts.exam_chart(exam_reach(frame), came(frame, *OUT))
    charts.lay(page, chart, at.box(80, 360, 1002, 1279), came(frame, *DRAWN))


SMALL = 324, 600, 756, 1032


def inside_words(frame: int) -> str:
    note = f"falla por {number(data.misses()[0], 2)}"
    return frame_of(*SMALL, 2.4) + text(1089, 26.7, NOTE, note)


def outside_words(frame: int) -> str:
    note = f"falla por {number(data.misses()[1], 2)}"
    return frame_of(*SMALL, 2.4) + text(1089, 26.7, NOTE, note)


def inside_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.error_map(inside=True), at.box(*SMALL))


def outside_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.error_map(inside=False), at.box(*SMALL))


def case_words(frame: int) -> str:
    well = data.lost_well()
    true, answer = came(frame, 4567, 4590), came(frame, 4637, 4662)
    return (
        text(1151, 36.5, NOTE, "cuesta de verdad", 313, true)
        + text(1296, 113, INK, f"*{number(data.truth()[well])}*", 313, true)
        + text(1151, 36.5, NOTE, "contesta la máquina", 766, answer)
        + text(1296, 113, RED, f"*{number(data.exam()[well])}*", 766, answer)
        + text(1417, 58.1, NOTE, "la red no la vio ni una vez")
    )


def case_pictures(page, at: View, frame: int) -> None:
    shape = (np.array(data.lost_well()) * 5 - 180).tolist()
    charts.molecule(page, shape, at.at(503, 660), 107 * at.scale)


def cut_pictures(page, at: View, frame: int) -> None:
    shot = np.clip(frame, 4795, 4900) if frame < 5015 else min(frame, 5190)
    charts.lay(page, relief(int(shot)), at.box(26, 500, 1034, 1252))


def wall_words(frame: int) -> str:
    top = data.wall()
    true, answer = data.truth()[top], data.exam()[top]
    says, slow = came(frame, 5310, 5334), came(frame, 5382, 5410)
    return (
        text(667, 34.3, NOTE, "de verdad", 270)
        + text(816, 91.7, INK, f"*{number(true)}*", 270)
        + text(975, 30, NOTE, "kJ/mol", 270)
        + text(667, 34.3, NOTE, "dice la máquina", 541, says)
        + text(816, 91.7, RED, f"*{number(answer)}*", 541, says)
        + text(667, 34.3, NOTE, "la reacción sale", 828, slow)
        + text(824, 101, RED, f"*× {number(data.slowing(), 0)}*", 828, slow)
        + text(975, 30, NOTE, "más lenta", 828, slow)
        + text(1217, 48, NOTE, f"{number(answer - true)} kJ/mol de más")
    )


ONLY = 335, 997, 745, 1407
LARGE = 66, 346, 1014, 1293


def one_words(frame: int) -> str:
    return frame_of(*ONLY, 2.4) + text(
        1462, 25.3, NOTE, "no tiene con quién compararse"
    )


def one_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.empty_map(), at.box(*ONLY))


def large_words(size: float, note: str) -> str:
    return frame_of(*LARGE, 5.3) + text(1414, size, NOTE, note)


def five_words(frame: int) -> str:
    return large_words(54.7, "mismos ejemplos, distinto punto de partida")


def five_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.doubt_map(), at.box(*LARGE))


def warns_words(frame: int) -> str:
    _, middle = charts.doubt_points()
    line = middle * (922, -919) + (80, 1279)
    dots = "".join(
        circle(at, 7, f'fill: rgb("{INK}"), stroke: 2pt + rgb("#FDFDFD")')
        for at in line
    )
    note = "donde no se ponen de acuerdo, es donde falla"
    return chart_frame() + curve(line, INK, 4.6) + dots + text(1414, 52.5, NOTE, note)


def warns_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.doubt_chart(), at.box(80, 360, 1002, 1279))


def pendulum_words(frame: int) -> str:
    pivot, long, reach = np.array([280, 577]), 350, np.radians(30)
    angle = -reach * np.cos(2 * np.pi * (frame - 6299) / 84)
    bob = pivot + long * np.array([np.sin(angle), np.cos(angle)])
    arc = np.linspace(-reach, reach, 40)
    path = pivot + 391 * np.column_stack([np.sin(arc), np.cos(arc)])
    equation = "theta'' + inline(g / L) op(\"sen\") theta = 0"
    marks = (
        curve(path, "#777777", 3, '"dotted"')
        + rule(*pivot, *bob, INK, 7)
        + disc(pivot, 12, INK)
        + disc(bob, 27, INK)
        + typeset.formula(655, 77.5, INK, equation, 688)
        + text(1260, 48.8, NOTE, "a un péndulo se le mete su ecuación y se arregla")
    )
    struck = came(frame, 6300, 6332)
    if struck > 0:
        start, stop = np.array([130, 1049]), np.array([969, 548])
        end = start + struck * (stop - start)
        marks += rule(*start, *end, faded(RED, 0.72), 17)
        marks += text(1013, 45.3, RED, "*aquí no hay ecuación que meter*", 688, struck)
    return marks


def teach_words(frame: int) -> str:
    return large_words(58.2, "200 formas nuevas, las que más discuten")


def teach_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.asked_map(), at.box(*LARGE))


def after_words(frame: int) -> str:
    before, now = (number(data.misses(after)[1], 1) for after in (False, True))
    return large_words(58.2, f"de {before} a {now}")


def after_pictures(page, at: View, frame: int) -> None:
    charts.lay(page, charts.error_map(after=True), at.box(*LARGE))


# The captions


@lru_cache(maxsize=1)
def captions() -> tuple[tuple[tuple[int, int, str], ...], ...]:
    """First and last frame of every caption, for the two lines."""
    inside, outside = data.misses()
    well, top = data.lost_well(), data.wall()
    true, answer = data.truth(), data.exam()
    after = data.exam(after=True)
    misses = data.answers()["misses"][data.ONE]
    much, little = number(misses[0]), number(data.grade(), 2)
    many = number(true.max(), 0)
    mild = number(data.samples()[1, 2])
    upper = (
        (505, 618, "Esta molécula es un trozo pequeño de proteína."),
        (626, 738, "A la red no le entra la molécula: le entran números."),
        (763, 876, "Y tiene que contestar uno solo:"),
        (895, 1002, "Dentro no hay ninguna ecuación de física."),
        (1009, 1116, "Le enseñas una forma cuya respuesta ya sabes,"),
        (1123, 1242, "y mueves cada perilla hacia donde falle menos."),
        (1333, 1440, "Esto es con lo que está hecho el experimento."),
        (1663, 1782, "Hacen falta ejemplos de cómo se dobla."),
        (1885, 1980, "Hay dos maneras de conseguirlos."),
        (2047, 2142, "A: dejo que la molécula se mueva de verdad."),
        (2149, 2244, "Doscientas mil formas, y solo pisan esta esquina."),
        (2329, 2430, "B: barro el mapa entero yo, punto por punto."),
        (2443, 2532, "Y a cada una le calculo lo que cuesta."),
        (2556, 2664, "Puesta como altura, esa energía es un paisaje."),
        (2671, 2784, "En azul, por dónde anduvo la rama A."),
        (2887, 2982, "Volvemos a A: es lo único que la red ve."),
        (2989, 3102, "Con esas doscientas mil formas aprende."),
        (3277, 3359, "Ahora le preguntamos."),
        (3475, 3576, "Cuatro de cuatro. Y así con veinte mil más."),
        (3583, 3696, f"Se equivoca por {little} en un paisaje de {many}."),
        (3847, 3942, "Pero aquí los dos caminos se juntan."),
        (4027, 4122, "Es la misma gráfica de antes."),
        (4159, 4249, "En rojo, lo que la rama A no pisó nunca."),
        (4298, 4380, "El examen, partido en dos."),
        (4399, 4482, f"donde no pasó nunca, por {number(outside)}."),
        (4549, 4638, "Esta forma de aquí es el caso extremo."),
        (4651, 4746, f"La red contesta {number(answer[well])}."),
        (4806, 4902, "Abramos el paisaje justo por ahí."),
        (4915, 5010, "Esto es la verdad, cortada por la mitad."),
        (5023, 5112, "Y esto es el paisaje que la red cree que hay."),
        (5118, 5210, "Donde había un hoyo, pone una montaña."),
        (5293, 5382, "La pared de al lado también le sube."),
        (5395, 5500, "De esa altura depende lo que tarda una reacción."),
        (5533, 5629, "¿Y no avisa de que no lo sabe?"),
        (5689, 5778, "Una sola no tiene con quién compararse."),
        (5791, 5892, "Se entrenan cinco, cambiando dónde empiezan."),
        (5905, 6000, "Donde hay ejemplos, las cinco dicen lo mismo."),
        (6007, 6107, "Esa discusión es el aviso."),
        (6127, 6222, "¿Se puede arreglar?"),
        (6265, 6354, "Al péndulo se le mete su ecuación y se arregla."),
        (6361, 6456, "el paisaje ES lo que se quiere aprender."),
        (6475, 6582, "Queda ir a buscar las respuestas que faltan."),
        (6685, 6792, f"Y el fallo baja a la mitad: de {number(outside)} a {number(data.misses(True)[1])}."),
        (6799, 6882, "Doscientos ejemplos bien elegidos"),
    )  # fmt: skip
    lower = (
        (553, 630, "se llama dipéptido de alanina y tiene 22 átomos"),
        (673, 749, "las 231 distancias entre cada par de sus átomos"),
        (805, 888, "cuánta energía cuesta doblarla de esa manera"),
        (943, 1014, f"solo 62{THIN}849 perillas, al principio puestas al azar"),
        (1051, 1128, "miras en cuánto se ha equivocado"),
        (1165, 1255, f"2640 veces: de fallar por {much} a fallar por {little}"),
        (1471, 1572, "los datos son propios: nada sacado de un libro"),
        (1705, 1794, "y calcular bien lo que cuesta cada forma es lento"),
        (2089, 2154, "20 nanosegundos, diez millones de pasos"),
        (2190, 2257, f"el {number(100 * data.seen().mean())} % del mapa; detrás hay una pared que no salta"),
        (2371, 2442, "5184 formas, una cada cinco grados"),
        (2605, 2676, "hondonadas donde la molécula está cómoda"),
        (2713, 2796, "casi todo el paisaje se queda fuera"),
        (3031, 3114, "el procedimiento de antes, dos mil seiscientos ajustes"),
        (3313, 3384, "formas del mismo montón con el que aprendió"),
        (3625, 3708, "con esa nota, un modelo así se publica y se usa"),
        (3889, 3955, "B sabe la verdad también donde la molécula no fue"),
        (4075, 4164, "solo que ahora se ve lo que quedaba fuera del encuadre"),
        (4338, 4404, f"donde la molécula sí pasó, se equivoca por {number(inside, 2)}"),
        (4435, 4494, "noventa veces peor, y la red es la misma"),
        (4590, 4656, "es una hondonada: la molécula estaría cómoda ahí"),
        (4693, 4771, "cincuenta de más: una hondonada convertida en montaña"),
        (4957, 5022, "el hoyo pequeño de la izquierda es esa forma"),
        (5335, 5399, f"la verdad son {number(true[top])} y ella dice {number(answer[top])}"),
        (5431, 5499, f"{number(answer[top] - true[top])} de más la hacen ocho veces más lenta"),
        (5725, 5790, f"contesta {number(answer[well])} tan segura como contesta {mild}"),
        (5947, 6012, "y donde no los hay, cada una dice una cosa"),
        (6307, 6395, "aquí no hay ecuación que meter:"),
        (6517, 6594, "las 200 formas en las que las cinco más discuten"),
        (6726, 6804, f"el hoyo vuelve a su sitio: {number(after[well])} contra {number(true[well])} de verdad"),
        (6829, 6888, "corrigen lo que doscientos mil no enseñaron"),
    )  # fmt: skip
    return upper, lower


@lru_cache(maxsize=8)
def said(y: float, size: float, color: str, body: str) -> np.ndarray:
    size *= next((k for k, starts in LARGER.items() if body.startswith(starts)), 1)
    fitted = (
        f"#context {{ let whole = text(size: {size}pt)[{body}]; "
        f"let part = calc.min(1, {ROOM}pt / measure(whole).width); "
        f"text(size: part * {size}pt)[{body}] }}"
    )
    return typeset.layer(text(y, size, color, fitted))


def speak(page: np.ndarray, frame: int) -> None:
    """The captions, on a band that hides the world behind them."""
    now = [
        (y, size, INK, body, smooth(min(frame - start, stop - frame) / LEAVES))
        for (y, size), lines in zip((UPPER, LOWER), captions(), strict=True)
        for start, stop, body in lines
        if start < frame < stop
    ]
    if frame > 6897:
        now.append((1592, 58, INK, "*Y no avisa.*", came(frame, 6961, 6973)))
    band = max((seen for *_, seen in now), default=0)
    part = page[BAND[0] : BAND[1]]
    part += band * (PAPER - part)
    for *what, seen in now:
        if seen > 0:
            typeset.stamp(page, said(*what), seen)


# The world


@lru_cache(maxsize=1)
def lines() -> tuple[tuple[str, np.ndarray], ...]:
    """The lines between the stops, in the world, each with the stop it leads to."""

    def there(stop: Stop, y: float) -> tuple[float, float]:
        return stop.x, stop.y + (y - 960) * stop.wide

    found = []
    for name, following, turn in JOINS:
        start, stop = STOPS[name], STOPS[following]
        above = there(start, start.leaves)
        below = there(stop, stop.title_y - 1.0 * stop.size)
        if turn:
            found.append((following, [above, (start.x, turn), (stop.x, turn), below]))
        else:
            found.append((following, [(stop.x, above[1]), below]))
    order = [*STOPS, None]
    for name, after in zip(STOPS, order[1:], strict=True):
        for owner, bit in zip((name, after), STOPS[name].bits, strict=False):
            found.append((owner, [there(STOPS[name], y) for y in bit]))
    return tuple((name, np.array(points)) for name, points in found)


def drawn_lines(frame: int) -> str:
    x, y, wide = track()[frame]
    wide = np.exp(wide)
    marks = []
    for name, line in lines():
        seen = came(frame, SINCE[name], SINCE[name] + 30)
        points = (line - (x, y)) / wide + (540, 960)
        low, high = points.min(0), points.max(0)
        if (
            seen > 0
            and high[1] > -10
            and low[1] < 1930
            and high[0] > -10
            and low[0] < 1090
        ):
            marks.append(
                curve(points.clip(-3000, 5000), faded(LINE, seen), WIDTH / wide)
            )
    return "".join(marks)


def shown(name: str, frame: int) -> tuple[float, float]:
    """How much of a stop's words and of its pictures has come."""
    start = SINCE[name]
    if start == 0:
        return 1, 1
    start += {"outside": 20, "five": 10, "teach": 15}.get(name, 0)
    return came(frame, start + 20, start + 32), came(frame, start + 28, start + 42)


def painted(frame: int) -> np.ndarray:
    page = np.broadcast_to(PAPER, (1920, 1080, 3)).astype(np.float32)
    marks = [drawn_lines(frame)]
    for name, stop in STOPS.items():
        at = view(frame, stop)
        x0, y0, x1, y1 = at.box(-20, 200, 1100, 1480)
        spoken, drawn = shown(name, frame)
        if spoken <= 0 or x1 < 0 or x0 > 1080 or y1 < 0 or y0 > 1920:
            continue
        if pictures := globals().get(f"{name}_pictures"):
            before = page.copy() if drawn < 1 else page
            pictures(page, at, frame)
            if drawn < 1:
                page[:] = before + drawn * (page - before)
        words = globals().get(f"{name}_words")
        body = words(frame) if words else ""
        if stop.title:
            size = (
                min(TITLE / stop.wide, LONGEST / at.scale)
                if name == "shapes"
                else stop.size
            )
            body += text(stop.title_y, size, INK, stop.title)
        percent = 100 * at.scale
        placed = (
            f"#place(top + left, dx: {at.left:.3f}pt, dy: {at.top:.3f}pt, "
            f"scale(x: {percent:.4f}%, y: {percent:.4f}%, origin: top + left, "
            f"box(width: 1080pt, height: 1920pt)[\n{body}]))\n"
        )
        if spoken < 1:
            layer = film.still(placed).copy()
            layer[..., 3] = np.rint(layer[..., 3] * spoken)
            typeset.stamp(page, layer)
        else:
            marks.append(placed)
    typeset.stamp(page, film.still("".join(marks)))
    speak(page, frame)
    page += came(frame, 6992, 7017) * (PAPER - page)
    return np.rint(page).clip(0, 255).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    yield from paint_all(render, frames)


if __name__ == "__main__":
    film.command("learner", reel, __doc__, FRAMES / 30)

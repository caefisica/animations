"""Render the reel on an energy surface: `python -m animations.alanine`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from animations import alanine_data as data
from animations import film, typeset
from animations.canvas import Camera, Canvas
from animations.film import Frame
from animations.marks import area, circle, curve, faded, rule, smooth
from animations.palette import comma
from animations.video import paint_all

FRAMES = 900
GROUND, PANEL = np.array([236, 240, 245.0]), "#E2E8F1"
INK, NOTE, LINE = "#111318", "#6C7077", "#7C7F85"
PURPLE, RUST = "#4B2278", "#AB4420"
DARK, BRIGHT, TOP = 17.0, 224.0, 60  # greys at 0 and at TOP kJ/mol
MAP, CHART = Frame(114, 436.5, 1140, 1462.5), Frame(517.5, 1005, 1140, 1462.5)

# Frames at which each stretch starts and stops.
SWEEP_PHI, ACROSS, SWEEP_PSI, BACK = (14, 180), (195, 215), (215, 410), (410, 460)
ROUTE, RETURN = (607, 667), (687, 702)
TABLE, PASS, HEAT, CENSUS = 500, 562, 705, 827
FIRST_PSI = 55
START = 12900  # row of the run at which the last scene begins
SCENES = ((3, 195), (195, 464), (464, 705), (705, 899))

# The molecule: the page axes in the frame of the backbone, and what is drawn.
AXES = np.array(
    [
        [0.94414, -0.08599, 0.31813],
        [0.01586, 0.97609, 0.21677],
        [-0.32916, -0.19962, 0.92293],
    ]
)
CENTRE, SCALE, NEARER = np.array([525.6, 438.5]), 41.83, 0.0303
COLOURS = {
    "green": (14, 112, 88),
    "acetyl": (92, 40, 138),
    "amide": (190, 82, 32),
    "N": (54, 82, 160),
    "O": (176, 42, 32),
    "H": (168, 159, 145),
}
BALL, SMALL_BALL, ROD = 0.345, 0.26, 0.115  # Å

# The surface: what a fit of the reference dots gives, in half turns of φ.
HEIGHT, PIVOT, FLOOR = 0.0103, 48.66, -1.6  # per kJ/mol, then kJ/mol
AWAY, LENS, MIDDLE = 12.02, 2195.0, np.array([545.3, 887.1])
KEYS = (0, 410, 425, 455, 470, 500, 540, 580, 620, 660, 700, 740, 780, 820, 860, 899)
TURN = (28.1, 28.1, 30.0, 39.6, 41.2, 42.6, 45.1, 48.3, 51.6, 54.4, 55.7, 57.0, 58.7, 60.9, 62.9, 64.2)  # fmt: skip
TILT = (33.9, 33.9, 34.0, 34.6, 35.3, 36.7, 38.9, 41.4, 43.5, 45.1, 46.0, 46.7, 48.0, 49.8, 51.3, 52.1)  # fmt: skip
FINE, MESH = 2, 2520  # samples in a pixel, points along each angle
VIEW = (240, 640, 900, 1190)  # left, top, right, bottom


class Now(NamedTuple):
    phi: float
    psi: float

    @property
    def energy(self) -> float:
        return float(data.energy(np.array(self)))


def share(frame: float, stretch: tuple[float, float]) -> float:
    return smooth((frame - stretch[0]) / (stretch[1] - stretch[0]))


def heat(frame: int) -> np.ndarray:
    """The angles of the run at 300 K so far."""
    turns, _ = data.motion()
    return turns[START : START + 1 + 4 * max(frame - HEAT, 0)]


def along(frame: int) -> float:
    """Degrees walked on the way from C7eq to C5."""
    return data.path().along[-1] * (share(frame, ROUTE) - share(frame, RETURN))


def now(frame: int) -> Now:
    well = data.wells()[0].at
    if frame < ACROSS[0]:
        return Now(-180 + 360 * share(frame, SWEEP_PHI), FIRST_PSI)
    if frame < SWEEP_PSI[0]:
        part = share(frame, ACROSS)
        return Now(-180 + part * (well[0] + 180), FIRST_PSI - part * (180 + FIRST_PSI))
    if frame < BACK[0]:
        return Now(well[0], -180 + 360 * share(frame, SWEEP_PSI))
    if frame < ROUTE[0]:
        return Now(well[0], 180 + share(frame, BACK) * (well[1] - 180))
    if frame < HEAT:
        path = data.path()
        return Now(
            *(np.interp(along(frame), path.along, path.at[:, k]) for k in (0, 1))
        )
    return Now(*heat(frame)[-1])


# Text


def words(y, size, color, body, x=540, align="center", style="") -> str:
    body = f'#text(font: "DejaVu Sans"{style})[{body}]'
    return typeset.line(y, size, color, body, x, align)


def bold(y, size, color, body, x=540, align="center") -> str:
    return words(y, size, color, body, x, align, ', weight: "bold"')


def mono(y, size, color, body, x, align, style="") -> str:
    body = body.replace(" ", "~")
    body = f'#text(font: "DejaVu Sans Mono"{style})[{body}]'
    return typeset.line(y, size, color, body, x, align)


def upwards(at, size, color, body, angle=-90.0) -> str:
    """Words turned about their middle."""
    return (
        f"#place(top + left, dx: {at[0] - 300:.2f}pt, dy: {at[1] - 300:.2f}pt, "
        "box(width: 600pt, height: 600pt, align(center + horizon, "
        f'rotate({angle:.2f}deg, text(font: "DejaVu Sans", size: {size}pt, '
        f'top-edge: "cap-height", fill: rgb("{color}"))[{body}]))))\n'
    )


def signed(value: float, digits: int = 1) -> str:
    return ("−" if value < 0 else "+") + comma(abs(value), digits)


# Letters come from DejaVu Sans, as in the rest of the page; the layout and the
# large symbols come from the maths font.
LETTERS = (
    '#let it(c) = text(font: "DejaVu Sans", style: "italic", c)\n'
    '#let up(c) = text(font: "DejaVu Sans", c)\n'
)
U_OF_R = 'it("U")up("(")it("R")up(")")'
EQUATIONS = (
    (
        (
            f'{U_OF_R} = limits(sum) it("K")_it("b") (it("b") - it("b")_up("0"))^up("2") '
            '+ limits(sum) it("K")_it("θ") (it("θ") - it("θ")_up("0"))^up("2") '
            '+ limits(sum) inline(it("V")_it("n") / up("2")) [up("1") + up("cos")(it("n")it("φ") - it("γ"))] '
            '+ limits(sum)_(it("i") < it("j")) [inline(it("A")_it("ij") / it("r")^up("12")) '
            '- inline(it("B")_it("ij") / it("r")^up("6")) '
            '+ inline((it("q")_it("i") it("q")_it("j")) / (up("4")it("π")it("ε")_up("0") it("r")))]'
        ),
        23.4,
    ),
    (
        (
            f'it("V")(it("φ"), it("ψ")) = limits(up("min"))_up("resto") {U_OF_R} '
            '#h(54pt) up("con ")it("φ")up(" y ")it("ψ")up(" sujetos")'
        ),
        31.5,
    ),
    (
        (
            'nabla#h(-0.15em)it("V") = up("0") #h(46pt) up("mínimo: ") it("λ")_up("1"), it("λ")_up("2") > up("0") '
            '#h(46pt) up("silla: ") it("λ")_up("1") < up("0") < it("λ")_up("2")'
        ),
        31,
    ),
    (
        (
            'it("m") dot.double(it("R")) = -nabla#h(-0.15em)it("V")(it("R")) - it("γ")it("m") dot(it("R")) '
            '+ it("ξ")(it("t"))'
        ),
        33.3,
    ),
)
RATE = 'it("k") = inline((it("k")_it("B")it("T")) / it("h")) thin it("e")^(-up("Δ")it("E")^up("‡") \\/ it("R")it("T"))'
TITLES = (
    "una coordenada",
    "dos coordenadas",
    "valles, pasos y caminos",
    "y ahora, 300 K",
)


def equation(body: str, size: float) -> str:
    return LETTERS + typeset.formula(646, size, INK, body)


@lru_cache(maxsize=64)
def layer(marks, *given) -> np.ndarray:
    return typeset.layer(marks(*given))


def heading(scene: int) -> str:
    return words(594, 39.1, RUST, TITLES[scene], style=', style: "italic"')


def frame_of_page() -> str:
    legend = bold(261, 49, PURPLE, "φ", 55, "left") + bold(
        321, 49, RUST, "ψ", 55, "left"
    )
    return (
        bold(175, 52.2, INK, "Superficie de Energía Potencial")
        + words(
            208.5,
            24,
            NOTE,
            "Dipéptido de alanina~ ·~ E(φ, ψ) con los otros 58 grados de libertad relajados",
        )
        + legend
        + words(258, 18.3, NOTE, "ala del acetilo", 99, "left")
        + words(318, 18.3, NOTE, "ala de la amida", 99, "left")
        + words(1545, 21.1, NOTE, "OpenMM~ ·~ AMBER99SB-ILDN~ ·~ vacío", 72, "left")
        + words(
            1545, 21.1, NOTE, "5184 puntos~ ·~ barrido relajado de 5°", 1008, "right"
        )
        + bold(1576, 22.3, INK, "Dinámica Molecular", 72, "left")
        + words(1576, 21.1, NOTE, "22 átomos~ ·~ Ace-Ala-NMe", 1008, "right")
        + colour_bar()
    )


def colour_bar() -> str:
    dark, bright = (f"rgb({v:.0f}, {v:.0f}, {v:.0f})" for v in (DARK, BRIGHT))
    return (
        words(742, 18.3, NOTE, "kJ/mol", 1007, "center")
        + words(771, 19, INK, str(TOP), 1007, "center")
        + words(1098, 19, INK, "0", 1007, "center")
        + "#place(top + left, dx: 998pt, dy: 780pt, rect(width: 19pt, height: 292pt, "
        f'stroke: rgb("{LINE}") + 1pt, fill: gradient.linear({bright}, {dark}, angle: 90deg)))\n'
    )


def readout(at: Now) -> str:
    energy = comma(max(at.energy, 0), 1)
    return (
        mono(246.6, 28.4, INK, f"φ ={signed(at.phi):>8}°", 1042, "right")
        + mono(281, 28.4, INK, f"ψ ={signed(at.psi):>8}°", 1042, "right")
        + mono(315.3, 28.4, INK, f"E ={energy:>7} kJ/mol", 1042, "right")
    )


# The molecule


@lru_cache(maxsize=1)
def poses() -> tuple[np.ndarray, list[tuple[int, int]], list[str]]:
    """The scan seen from the backbone. The three hydrogens of a methyl are the
    same atom to the force field, so each keeps the name of the nearest one."""
    _, sites, names = data.scan()
    index = {name: k for k, name in enumerate(names)}
    origin = sites[..., index["ALA.CA"], None, :]
    first = sites[..., index["ALA.N"], :] - origin[..., 0, :]
    second = sites[..., index["ALA.C"], :] - origin[..., 0, :]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    third = np.cross(first, second)
    third /= np.linalg.norm(third, axis=-1, keepdims=True)
    axes = np.stack([first, np.cross(third, first), third], axis=-1)
    seen = (sites - origin) @ axes
    one = seen[20, 47]
    away = np.linalg.norm(one[:, None] - one, axis=-1)
    hydrogen = np.array([name.split(".")[1][0] == "H" for name in names])
    limit = np.where(hydrogen[:, None] | hydrogen, 1.25, 1.75)
    limit[hydrogen[:, None] & hydrogen] = 0
    bonds = [(a, b) for a, b in np.argwhere(away < limit) if a < b]
    return seen, bonds, names


def pose(at: Now) -> np.ndarray:
    """The atoms between the four nearest points of the scan, in Å."""
    seen, _, names = poses()
    place = (np.array(at) + 180) / data.STEP
    cell = np.floor(place).astype(int)
    part = place - cell
    corners = [
        seen[tuple((cell + step) % 72)] for step in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    methyls = [
        [k for k, name in enumerate(names) if name.startswith(tag)]
        for tag in ("ACE.H", "ALA.HB", "NME.H")
    ]
    methyls[2] = [k for k in methyls[2] if names[k] != "NME.H"]
    weights = np.outer((1 - part[0], part[0]), (1 - part[1], part[1])).ravel()
    main = corners[int(weights.argmax())]
    total = np.zeros_like(main)
    for corner, weight in zip(corners, weights, strict=True):
        corner = corner.copy()
        for group in methyls:
            turns = [np.roll(group, k) for k in range(3)]
            corner[group] = corner[
                min(turns, key=lambda t: ((corner[t] - main[group]) ** 2).sum())
            ]
        total += weight * corner
    return total


def paint_of(name: str) -> np.ndarray:
    residue, atom = name.split(".")
    if atom[0] in "HNO":
        return np.array(COLOURS[atom[0]], float)
    if name in ("ACE.C", "ACE.CH3"):
        return np.array(COLOURS["acetyl"], float)
    return np.array(COLOURS["amide" if residue == "NME" else "green"], float)


def molecule(page: np.ndarray, at: Now) -> None:
    _, bonds, names = poses()
    sites = pose(at) @ AXES.T
    wide = 1 / (1 - NEARER * sites[:, 2])
    spots = np.column_stack([sites[:, :2] * wide[:, None], sites[:, 2]])
    spots[:, 0] += (CENTRE[0] - 540) / SCALE
    top, height = 230, 340
    # Depths far in front of the pivot keep the picture out of the fog.
    spots[:, 2] += 20
    canvas = Canvas(Camera(0, SCALE, CENTRE[1], 0), 1, top, height)
    canvas.colour[:] = GROUND
    canvas.outline = 1.4 / SCALE
    paints = [paint_of(name) for name in names]
    for a, b in bonds:
        pair = {names[a], names[b]}
        whole = None
        if pair == {"ALA.N", "ALA.CA"}:
            whole = COLOURS["acetyl"]
        elif pair == {"ALA.CA", "ALA.C"}:
            whole = COLOURS["amide"]
        middle = (spots[a] + spots[b]) / 2
        for k in (a, b):
            colour = paints[k] if whole is None else np.array(whole, float)
            canvas.rod(spots[k], middle, ROD * wide[k], colour)
    for k, name in enumerate(names):
        radius = SMALL_BALL if name.split(".")[1][0] == "H" else BALL
        canvas.ball(spots[k], radius * wide[k], paints[k])
    page[top : top + height] = canvas.strip()


# The surface


class Lens(NamedTuple):
    turn: float
    tilt: float

    def page(self, phi, psi, energy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Page x and y, and the distance from the eye."""
        x, y = np.asarray(phi) / 180, np.asarray(psi) / 180
        z = HEIGHT * (np.asarray(energy) - PIVOT)
        ct, st = np.float32(np.cos(self.turn)), np.float32(np.sin(self.turn))
        ce, se = np.float32(np.cos(self.tilt)), np.float32(np.sin(self.tilt))
        away = y * ct - x * st
        depth = AWAY + away * ce - z * se
        right = MIDDLE[0] + LENS * (x * ct + y * st) / depth
        return right, MIDDLE[1] - LENS * (z * ce + away * se) / depth, depth


@lru_cache(maxsize=1)
def eased() -> np.ndarray:
    """Turn and tilt of every frame, in radians."""
    whole = np.arange(FRAMES)
    weight = np.hanning(33)
    weight /= weight.sum()
    kept = []
    for values in (TURN, TILT):
        plain = np.pad(
            np.interp(whole, KEYS, values), 16, "reflect", reflect_type="odd"
        )
        kept.append(np.convolve(plain, weight, "valid"))
    return np.radians(np.stack(kept, -1))


def lens(frame: int) -> Lens:
    return Lens(*eased()[frame])


def greys(energy: np.ndarray) -> np.ndarray:
    return DARK + (BRIGHT - DARK) * np.clip(energy / TOP, 0, 1)


@lru_cache(maxsize=1)
def mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """φ, ψ, energy and grey, from the far corner to the near one."""
    phi = np.linspace(-180, 180, MESH)
    psi = np.linspace(180, -180, MESH)
    high = np.concatenate(
        [
            data.energy(np.stack(np.meshgrid(part, psi, indexing="ij"), -1))
            for part in np.array_split(phi, 40)
        ]
    )
    gone = np.gradient(high, phi, psi)
    # Light from above and the left, so that slopes of one height differ.
    rise = [HEIGHT * 180 * part for part in gone]
    lit = (0.35 * rise[0] - 0.2 * rise[1] + 1) / np.sqrt(
        1 + rise[0] ** 2 + rise[1] ** 2
    )
    grey = np.clip(greys(high) * (0.86 + 0.16 * np.clip(lit, 0, 1.1)), 0, 250)
    return tuple(a.astype(np.float32) for a in (phi, psi, high, grey))


def surface(page: np.ndarray, frame: int, limit: float) -> tuple[Lens, np.ndarray]:
    """Draw the part up to ψ = limit. Return its depth, for what lies on it."""
    left, top, right, bottom = VIEW
    wide, tall = (right - left) * FINE, (bottom - top) * FINE
    look = lens(frame)
    depth = np.full(wide * tall, np.inf, np.float32)
    if limit <= -180:
        return look, depth.reshape(tall, wide)
    phi, psi, high, grey = mesh()
    first = int(np.searchsorted(-psi, -limit))
    x, y, away = look.page(phi[:, None], psi[None, first:], high[:, first:])
    column = ((x - left) * FINE).astype(np.int32)
    row = ((y - top) * FINE).astype(np.int32)
    inside = (column >= 0) & (column < wide) & (row >= 0) & (row < tall)
    place = (row * wide + column)[inside]
    # Later points are nearer, and the last one written stays.
    ink = np.zeros(wide * tall, np.float32)
    ink[place] = grey[:, first:][inside]
    depth[place] = away[inside]
    part = page[top:bottom, left:right]
    shape = (bottom - top, FINE, right - left, FINE)
    seen = np.isfinite(depth).reshape(shape).mean((1, 3))[..., None]
    mean = ink.reshape(shape).mean((1, 3))[..., None]
    part[:] = part * (1 - seen) + mean
    return look, depth.reshape(tall, wide)


def on_surface(look: Lens, depth: np.ndarray, at: np.ndarray, color, width) -> str:
    """A line on the surface, without the stretches that the surface hides."""
    if len(at) < 2:
        return ""
    x, y, away = look.page(*at.T, data.energy(at))
    left, top, *_ = VIEW
    column = np.clip(((x - left) * FINE).astype(int), 0, depth.shape[1] - 1)
    row = np.clip(((y - top) * FINE).astype(int), 0, depth.shape[0] - 1)
    free = away <= depth[row, column] + 0.05
    apart = np.abs(np.diff(at, axis=0)).max(1) > 180
    line = np.column_stack([x, y])
    marks, start = [], 0
    for k in range(1, len(at) + 1):
        if k == len(at) or not free[k] or not free[k - 1] or apart[k - 1]:
            if k - start > 1:
                marks.append(curve(line[start:k], color, width))
            start = k
    return "".join(marks)


def floor(frame: int) -> str:
    """The two edges of the floor, with a mark every 90°, and the upright."""
    look = lens(frame)
    marks = []

    def spot(phi, psi, energy=FLOOR):
        return np.array(look.page(phi, psi, energy)[:2])

    corner, turns = spot(180, -180), (-180, -90, 0, 90, 180)
    for start, stop, name, color, tick in (
        (spot(-180, -180), corner, "φ (°)", PURPLE, lambda t, d: spot(t, -180 + d)),
        (corner, spot(180, 180), "ψ (°)", RUST, lambda t, d: spot(180 + d, t)),
    ):
        marks.append(rule(*start, *stop, LINE, 1.4))
        marks += [rule(*tick(t, -5), *tick(t, 5), LINE, 1.4) for t in turns]
        way = (stop - start) / np.linalg.norm(stop - start)
        out = np.array([-way[1], way[0]])
        at = (start + stop) / 2 + 45 * out
        marks.append(
            upwards(at, 22, color, name, np.degrees(np.arctan2(way[1], way[0])))
        )
    marks.append(rule(*spot(180, 180), *spot(180, 180, 100), LINE, 1.4))
    return "".join(marks)


# The two charts


def onto(frame: Frame, x, y, xs, ys) -> np.ndarray:
    """Page points of values, for a chart with these limits."""
    across = np.interp(x, xs, (frame.left, frame.right))
    return np.column_stack([across, frame.base + (np.asarray(y) - ys[0]) * (frame.top - frame.base) / (ys[1] - ys[0])])  # fmt: skip


TURNS = ((-180, 180), (-180, 180))


def ticks(frame: Frame, xs, ys, x_span, y_span) -> str:
    marks = [
        rule(frame.left, frame.top, frame.left, frame.base, LINE, 1.4),
        rule(frame.left, frame.base, frame.right, frame.base, LINE, 1.4),
    ]
    for value in xs:
        ((x, y),) = onto(frame, value, y_span[0], x_span, y_span)
        marks.append(rule(x, y, x, y + 6, INK, 1.4))
        marks.append(words(1488, 18.6, INK, f"{value}".replace("-", "−"), x))
    for value in ys:
        ((x, y),) = onto(frame, x_span[0], value, x_span, y_span)
        marks.append(rule(x - 6, y, x, y, INK, 1.4))
        marks.append(
            words(y + 7, 18.6, INK, f"{value}".replace("-", "−"), x - 10, "right")
        )
    return "".join(marks)


def panel(frame: Frame) -> str:
    corners = [
        (frame.left, frame.top),
        (frame.right, frame.top),
        (frame.right, frame.base),
        (frame.left, frame.base),
    ]
    return area(np.array(corners), PANEL)


def map_axes() -> str:
    return (
        ticks(MAP, (-180, -90, 0, 90, 180), (-180, -90, 0, 90, 180), *TURNS)
        + words(1517, 21, PURPLE, "φ (°)", 275)
        + upwards((33, 1301), 21, RUST, "ψ (°)")
    )


@lru_cache(maxsize=1)
def map_picture() -> np.ndarray:
    """The energy over the map, one sample in the middle of each pixel."""
    wide, tall = round(MAP.right - MAP.left), round(MAP.base - MAP.top)
    phi = -180 + 360 * (np.arange(wide) + 0.5) / wide
    psi = 180 - 360 * (np.arange(tall) + 0.5) / tall
    return data.energy(np.stack(np.meshgrid(phi, psi), -1))


@lru_cache(maxsize=1)
def contours() -> np.ndarray:
    """How much of each pixel a level line covers, every 5 kJ/mol up to TOP."""
    high = map_picture()
    steep = np.hypot(*np.gradient(high)) + 1e-3
    away = np.abs(high - 5 * np.clip(np.rint(high / 5), 1, TOP / 5)) / steep
    return np.clip(1.05 - away, 0, 1)


def fill_map(page: np.ndarray, frame: int, limit: float) -> None:
    high = map_picture()
    left, top = round(MAP.left), round(MAP.top)
    first = round((180 - limit) / 360 * len(high))
    ink = greys(high)
    ink = ink + 0.42 * smooth((frame - 407) / 8) * contours() * (215 - ink)
    part = page[top + first : top + len(high), left : left + high.shape[1]]
    part[:] = ink[first:, :, None]


def ring(at, radius: float = 6.5) -> str:
    style = f'fill: rgb("#FFFFFF"), stroke: rgb("{INK}") + 2.6pt'
    return circle(at, radius, style)


def mark_of_well(k: int) -> str:
    """A dot and a name with a light edge, to read it over dark and bright."""
    well = data.wells()[k]
    ((x, y),) = onto(MAP, *well.at, *TURNS)
    name = bold(y + (32 if k == 1 else -13), 20, INK, well.name, x + 12, "left")
    halo = name.replace(
        'weight: "bold"', 'weight: "bold", stroke: rgb("#F4F5F8") + 5pt'
    )
    return circle((x, y), 4, 'fill: rgb("#FFFFFF")') + halo + name


def cross() -> str:
    path = data.path()
    ((x, y),) = onto(MAP, *path.at[path.energy.argmax()], *TURNS)
    return rule(x - 5, y - 5, x + 5, y + 5, RUST, 3) + rule(
        x - 5, y + 5, x + 5, y - 5, RUST, 3
    )


def route(frame: int) -> np.ndarray:
    """The part of the path already drawn, ahead of the molecule."""
    path = data.path()
    return path.at[: 1 + round((len(path.at) - 1) * share(frame, (596, 628)))]


def map_marks(frame: int, at: Now) -> str:
    marks = ""
    if frame < BACK[0]:
        ((_, y),) = onto(MAP, 0, at.psi, *TURNS)
        marks += rule(MAP.left, y, MAP.right, y, PURPLE, 2.4)
    walked = route(frame)
    if len(walked) > 1:
        marks += curve(onto(MAP, *walked.T, *TURNS), RUST, 3)
    if frame >= HEAT:
        line = heat(frame)
        cuts = np.flatnonzero(np.abs(np.diff(line, axis=0)).max(1) > 180) + 1
        for run in np.split(line, cuts):
            if len(run) > 1:
                marks += curve(onto(MAP, *run.T, *TURNS), faded(RUST, 0.6), 1.6)
    (spot,) = onto(MAP, *at, *TURNS)
    return marks + ring(spot)


SLICE = ((-180, 180), (0, 100))
PHI = np.linspace(-180, 180, 241)


def slice_axes() -> str:
    return (
        ticks(CHART, (-180, -90, 0, 90, 180), range(0, 101, 20), *SLICE)
        + words(1517, 21, PURPLE, "φ (°)", 760)
        + upwards((449, 1301), 19.5, INK, "E (kJ/mol)")
    )


def cut(psi: float) -> np.ndarray:
    at = np.column_stack([PHI, np.full(len(PHI), psi)])
    return onto(CHART, PHI, np.clip(data.energy(at), 0, 100), *SLICE)


def slice_marks(frame: int, at: Now) -> str:
    """E(φ) at this ψ, over the cuts the sweep already left behind."""
    marks = ""
    if frame > SWEEP_PSI[0]:
        reached = 180 if frame >= BACK[0] else at.psi
        for psi in range(-170, int(np.floor(reached)) - 5, 20):
            marks += curve(cut(psi), faded(PURPLE, 0.16), 1.3)
    line = cut(at.psi)
    (dot,) = onto(CHART, at.phi, max(at.energy, 0), *SLICE)
    if frame < ACROSS[0]:
        line = np.vstack([line[line[:, 0] < dot[0]], dot])
    if len(line) > 1:
        under = np.vstack([line, (line[-1, 0], CHART.base), (line[0, 0], CHART.base)])
        marks += area(under, faded(PURPLE, 0.15)) + curve(line, PURPLE, 3.4)
    label = (
        signed(at.psi, 0).replace("+0", "0") if abs(at.psi) < 0.5 else signed(at.psi, 0)
    )
    return marks + ring(dot) + words(1180, 22, RUST, f"ψ = {label}°", 995, "right")


def table_head() -> str:
    marks = bold(1172, 26.1, INK, "los mínimos, medidos", 537, "left")
    marks += words(1210, 18.6, NOTE, "pozo", 542, "left")
    for text, x in (("φ", 727), ("ψ", 852), ("ΔE (kJ/mol)", 990)):
        marks += words(1210, 18.6, NOTE, text, x, "right")
    return marks


def table_row(k: int) -> str:
    well, y = data.wells()[k], 1254 + 37 * k
    marks = bold(y, 21.5, INK, well.name, 542, "left")
    for text, x in (
        (f"{signed(well.at[0])}°", 729),
        (f"{signed(well.at[1])}°", 855),
        (comma(abs(well.energy), 2), 990),
    ):
        marks += mono(y, 21, INK, text, x, "right")
    return marks + mark_of_well(k)


def profile_span() -> tuple[tuple[float, float], tuple[float, float]]:
    path = data.path()
    return (0, path.along[-1]), (0, 1.3 * path.energy.max())


def profile_still() -> str:
    """The energy along the path, and the height of its pass."""
    path, span = data.path(), profile_span()
    line = onto(CHART, path.along, path.energy, *span)
    barrier = path.energy.max()
    ((x, high),) = onto(CHART, 18, barrier, *span)
    low = CHART.base
    under = np.vstack([line, (CHART.right, low), (CHART.left, low)])
    heads = [
        area(np.array([(x, tip), (x - 4, tip + way), (x + 4, tip + way)]), INK)
        for tip, way in ((high, 10), (low, -10))
    ]
    return (
        ticks(CHART, (0, 25, 50, 75, 100, 125), (0, 2, 4, 6, 8, 10), *span)
        + area(under, faded(RUST, 0.14))
        + curve(
            np.array([(CHART.left, high), (CHART.right, high)]), NOTE, 1.3, "(5pt, 3pt)"
        )
        + curve(line, RUST, 3.4)
        + rule(x, high + 4, x, low - 4, INK, 1.4)
        + "".join(heads)
        + bold(1344, 23.9, INK, f"barrera {comma(barrier, 1)} kJ/mol", x + 16, "left")
        + words(1517, 21, INK, "camino (° de arco)", 761)
        + upwards((462, 1301), 19.5, INK, "E (kJ/mol)")
    )


def profile_dot(frame: int) -> str:
    path, walked = data.path(), along(frame)
    energy = np.interp(walked, path.along, path.energy)
    return ring(onto(CHART, walked, energy, *profile_span())[0])


CLOCK = ((0, 0.4 * (FRAMES - HEAT)), (0, 20))


def clock_axes() -> str:
    barrier = data.path().energy.max()
    ((_, y),) = onto(CHART, 0, barrier, *CLOCK)
    return (
        ticks(CHART, (0, 20, 40, 60), (0, 5, 10, 15), *CLOCK)
        + curve(np.array([(CHART.left, y), (CHART.right, y)]), NOTE, 1.3, "(5pt, 3pt)")
        + bold(1180, 25.9, RUST, "300 K", 535, "left")
        + words(1177, 20.5, INK, f"barrera {barrier:.0f} kJ/mol", 993, "right")
        + words(1517, 21, INK, "tiempo (ps)", 761)
        + upwards((462, 1301), 19.5, INK, "E (kJ/mol)")
    )


def clock_marks(frame: int) -> str:
    line = heat(frame)
    if len(line) < 2:
        return ""
    time = np.arange(len(line)) * data.motion()[1]
    points = onto(CHART, time, np.clip(data.energy(line), 0, 20), *CLOCK)
    under = np.vstack([points, (points[-1, 0], CHART.base), (CHART.left, CHART.base)])
    return area(under, faded(RUST, 0.14)) + curve(points, RUST, 2.4)


def census() -> str:
    """What the whole run says, and why C7ax stays empty."""
    marks = bold(1218, 24.7, INK, "en los 20 ns completos", 546, "left")
    for k, percent in enumerate(data.shares()):
        y = 1262 + 35 * k
        marks += bold(y, 23, INK, data.NAMES[k], 556, "left")
        marks += mono(y, 24, INK, f"{comma(percent, 1)} %", 765, "right")
    barrier = data.pass_to_c7ax()
    for k, text in enumerate(
        (
            f"C7ax está solo {comma(data.wells()[2].energy, 1)} kJ/mol más arriba.",
            f"Lo que lo deja vacío es su paso: {barrier:.0f} kJ/mol,",
            f"una travesía cada {data.wait(barrier):.0f} ns. La corrida dura 20 ns.",
        )
    ):
        marks += words(1387 + 28 * k, 18.4, "#50545C", text, 546, "left")
    return marks


# The page


def right_side(page: np.ndarray, frame: int, at: Now) -> None:
    typeset.stamp(page, layer(panel, CHART))
    if frame < TABLE:
        typeset.stamp(page, layer(slice_axes))
        typeset.stamp(page, typeset.layer(slice_marks(frame, at)))
        return
    if frame < HEAT:
        change = share(frame, (630, 645))
        if change < 1:
            typeset.stamp(
                page, layer(table_head), smooth((frame - TABLE + 6) / 8) * (1 - change)
            )
        if change > 0:
            typeset.stamp(page, layer(profile_still), change)
            typeset.stamp(page, typeset.layer(profile_dot(frame)), change)
        return
    dim = 1 - 0.8 * share(frame, (CENSUS, CENSUS + 13))
    typeset.stamp(page, layer(clock_axes))
    typeset.stamp(page, typeset.layer(clock_marks(frame)), dim)
    if dim < 1:
        typeset.stamp(page, layer(census), (1 - dim) / 0.8)


def wells_and_pass(page: np.ndarray, frame: int) -> None:
    """The rows of the table and their marks on the map come together."""
    gone = share(frame, (630, 645))
    for k in range(3):
        if opacity := smooth((frame - TABLE - 1 - 10 * k) / 11):
            typeset.stamp(page, layer(mark_of_well, k), opacity)
            if gone < 1:
                row = layer(table_row, k).copy()
                row[:, : round(CHART.left)] = 0
                typeset.stamp(page, row, opacity * (1 - gone))
    if opacity := smooth((frame - PASS) / 14):
        typeset.stamp(page, layer(cross), opacity)


def scene_words(page: np.ndarray, frame: int) -> None:
    for k, (start, stop) in enumerate(SCENES):
        opacity = share(frame, (start, start + 14)) - share(
            frame, (stop - 15, stop - 1)
        )
        if opacity <= 0:
            continue
        typeset.stamp(page, layer(heading, k), opacity)
        turned = share(frame, (CENSUS, CENSUS + 13)) if k == 3 else 0
        typeset.stamp(page, layer(equation, *EQUATIONS[k]), opacity * (1 - turned))
        if turned:
            typeset.stamp(page, layer(equation, RATE, 31), opacity * turned)


def painted(frame: int) -> np.ndarray:
    page = np.broadcast_to(GROUND, (1920, 1080, 3)).astype(np.float64)
    at = now(frame)
    molecule(page, at)
    typeset.stamp(page, layer(frame_of_page))
    typeset.stamp(page, typeset.layer(readout(at) + floor(frame)))
    scene_words(page, frame)

    limit = -180 if frame < SWEEP_PSI[0] else 180 if frame >= BACK[0] else at.psi
    look, depth = surface(page, frame, limit)
    marks = ""
    if frame < BACK[0]:
        reach = at.phi if frame < ACROSS[0] else 180
        phi = np.linspace(-180, reach, max(2, round(reach + 181)))
        line = np.column_stack([phi, np.full(len(phi), at.psi)])
        marks += on_surface(look, depth, line, PURPLE, 3.4)
    marks += on_surface(look, depth, route(frame), RUST, 3)
    if frame >= HEAT:
        marks += on_surface(look, depth, heat(frame), faded(RUST, 0.6), 1.6)
    dot = np.array(look.page(*at, at.energy)[:2])
    typeset.stamp(page, typeset.layer(marks + ring(dot)))

    typeset.stamp(page, layer(panel, MAP))
    if limit > -180:
        fill_map(page, frame, limit)
    typeset.stamp(page, layer(map_axes))
    right_side(page, frame, at)
    wells_and_pass(page, frame)
    typeset.stamp(page, typeset.layer(map_marks(frame, at)))
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    # The workers inherit these instead of making them again.
    data.path(), data.shares(), data.pass_to_c7ax(), mesh(), poses(), contours()
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("alanine", reel, __doc__, FRAMES // 30)

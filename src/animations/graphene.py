"""Render the graphene reel: `python -m animations.graphene [--out DIR]`."""

from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache

import numpy as np
from PIL import ImageColor

from animations import canvas, film
from animations.film import INK
from animations.graphene_data import OUT, cone, corrected, gaps
from animations.lab_page import CHART, Marks, Sheet, arrow, compose, titled
from animations.maghemite import big, small, spaced
from animations.marks import area, circle, curve, rule, smooth
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import FPS, paint_all

SECONDS = 30
LAST = SECONDS * FPS - 1

# Scenes are cut at these frames.
BILAYER, FIT, CORNER, BARS, SHIFT, END = 115, 260, 440, 635, 770, LAST + 100
LANDS = 196  # when the second layer reaches its place

VIEW = (190, 400, 890, 946)
MIDDLE, REACH = np.array([540, 607]), 8.5  # page px, Å
SCALE, ELEVATION = 39.27, np.radians(34)
# For each crystal, the turn of the camera and where the page has its origin.
PLACES = {
    "graphene": (32, (559.6, 678.2)),
    "bc3": (32, (592.4, 552.3)),
    "b4c3": (272, (412.3, 729.8)),
}
NAMES = {
    "graphene": "grafeno",
    "bc3": "grafeno-BC#sub[3]",
    "b4c3": "grafeno-B#sub[4]C#sub[3]",
    "borophene": "grafeno-borofeno",
}
FAR = 11.0  # Å, where the second layer comes from
BOND = 1.95  # Å, the longest one

GREY, FAINT, MUTED = "#B4B4B4", "#D0D0D0", "#6A6A6A"
PUBLISHED = {"bc3": 50, "b4c3": 20}  # meV


@lru_cache(maxsize=8)
def run(tag: str) -> dict[str, np.ndarray]:
    with np.load(OUT) as data:
        return {
            key.removeprefix(tag + "_"): data[key]
            for key in data
            if key.startswith(tag)
        }


@lru_cache(maxsize=8)
def measure(tag: str) -> dict[str, float]:
    """The gap on the path at K, what its distance to K adds, and the rest."""
    data = run(tag)
    measured, nearest = gaps(data), data["away"].argmin()
    square, slope, quality = cone(data["away"], measured)
    away, gap = float(data["away"][nearest]), float(measured[nearest])
    return {
        "away": away,
        "gap": gap,
        "slope": slope,
        "square": square,
        "quality": quality,
        "artefact": slope * away,
        "corrected": corrected(gap, slope * away),
    }


# The crystals.


def layers(system: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The atoms around the middle of the picture, from graphene down."""
    data = run(f"{system}_pbe")
    turn, origin = PLACES[system]
    places = data["sites"] - [0, 0, data["sites"][:, 2].max()]
    shifts = np.array([(i, j, 0) for i in range(-12, 13) for j in range(-12, 13)])
    sites = (places[None] + (shifts @ data["cell"])[:, None]).reshape(-1, 3)
    boron = np.tile(data["boron"], len(shifts))
    right, down = (MIDDLE - origin) / SCALE
    near = down / np.sin(ELEVATION)
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    centre = np.array([right * cos + near * sin, right * sin - near * cos])
    kept = np.linalg.norm(sites[:, :2] - centre, axis=1) < REACH
    sites, boron = sites[kept], boron[kept]
    return sites, boron, sites[:, 2] < -1.5


def spacing(system: str) -> float:
    sites, _, low = layers(system)
    return float(sites[~low, 2].mean() - sites[low, 2].mean())


def mix(first: str, second: str, part: float) -> str:
    ends = np.array([ImageColor.getrgb(first), ImageColor.getrgb(second)], float)
    red, green, blue = np.rint((1 - part) * ends[0] + part * ends[1]).astype(int)
    return f"#{red:02X}{green:02X}{blue:02X}"


def shade(depth: float, far: str, near: str) -> str:
    return mix(far, near, float(np.clip((depth + 7) / 12, 0, 1)))


@lru_cache(maxsize=4)
def drawing(system: str, apart: float, drawn: float) -> np.ndarray:
    """The crystal with its layers `apart`, down to the page height `drawn`."""
    sites, boron, low = layers(system)
    turn, origin = PLACES[system]
    camera = canvas.Camera(np.radians(turn), SCALE, origin[1], ELEVATION)
    if low.any():
        sites = sites - np.outer(low, [0, 0, apart - spacing(system)])
    right, up, depth = camera.view(sites).T
    spots = np.column_stack([origin[0] + SCALE * right, origin[1] - SCALE * up])
    spots -= VIEW[:2]
    gone = np.linalg.norm(sites[:, None] - sites[None], axis=2)
    pairs = np.argwhere(np.triu((gone > 0.1) & (gone < BOND)))
    paper = "#FDFDFD"
    items = []
    for i, j in pairs:
        items.append((depth[[i, j]].mean(), spots[[i, j], 1].mean(), (i, j)))
    # An atom goes over the bonds it ends.
    items += [(depth[i] + 0.75, spots[i, 1], (i,)) for i in range(len(sites))]
    sheet = Sheet(VIEW)
    for place, height, ends in sorted(items):
        seen = smooth((drawn - VIEW[1] - height) / 24)
        if not seen:
            continue
        i, under = ends[0], low[ends[0]]
        if len(ends) == 2:
            a, b = spots[list(ends)]
            sheet.stroke(a, b, 3.1 + 4.6 * seen, paper)
            color = shade(place, "#7E7E7E", "#3C3C3C" if under else "#262626")
            sheet.stroke(a, b, 3.1, mix(paper, color, seen))
        else:
            color = shade(
                place, *(("#D08A96", "#B23B38") if under else ("#6E6E6E", "#1E1E1E"))
            )
            sheet.disc(spots[i], 6.2 if boron[i] else 4.9, mix(paper, color, seen))
    return sheet.picture()


def apart(frame: int) -> float:
    left = 1 - smooth((frame - 121) / (LANDS - 121))
    return spacing("bc3") + (FAR - spacing("bc3")) * left


def picture(frame: int) -> tuple[np.ndarray, float]:
    whole = VIEW[3] + 50
    if frame < BILAYER:
        return drawing("graphene", 0, min(430 + 7.6 * (frame - 4), whole)), 1
    if frame < CORNER:
        return drawing("bc3", apart(frame), whole), 1
    if frame < BARS:
        return drawing("graphene", 0, whole), 1
    return drawing("b4c3", spacing("b4c3"), whole), 1


# Words.


def value(tag: str, key: str = "gap") -> str:
    return comma(measure(tag)[key], 1)


def title() -> str:
    return titled(f"Grafeno: {value('graphene_hse')} meV de brecha donde hay 0", 52.5)


def lattice() -> str:
    side = float(np.linalg.norm(run("graphene_pbe")["cell"][0]))
    return spaced("grafeno", f"$bold(a) =$ {comma(side, 3)} Å")


def approach(frame: int) -> str:
    if frame >= LANDS - 3:
        return settled("bc3")
    return spaced(
        NAMES["bc3"], f"$bold(d) =$ {comma(round(2 * apart(frame)) / 2, 1)} Å"
    )


def settled(system: str) -> str:
    return spaced(NAMES[system], f'$bold(d_"IL") =$ {comma(spacing(system), 2)} Å')


def alone(body: str) -> str:
    return formula(1120, 47, INK, body)


def massive() -> str:
    return big(
        "H = planck v thin (sigma_x q_x + sigma_y q_y) + 1/2 thin Delta thin sigma_z"
    ) + small("grafeno: $Delta = 0$ por simetría")


def split() -> str:
    return alone("E_(plus.minus) = plus.minus sqrt((planck v q)^2 + (Delta \\/ 2)^2)")


def squared() -> str:
    return alone("g^2 = Delta^2 + (2 planck v)^2 thin delta k^2")


def fitted() -> str:
    found = measure("bc3_pbe")
    gap, quality = comma(found["square"] ** 0.5, 1), comma(found["quality"], 3)
    return big(f'Delta = "{gap}" thin "meV" #h(74pt) R^2 = "{quality}"') + small(
        f"{NAMES['bc3']}, PBE"
    )


def typed() -> str:
    away = comma(measure("graphene_hse")["away"], 4)
    return big('k_"camino" = ("0,333"; thick "0,333"; thick 0) eq.not K') + small(
        f'$delta k = 4 pi \\/ 3000 thin a = "{away}"$ Å$""^(-1)$'
    )


def artefact() -> str:
    found = value("graphene_hse", "artefact")
    return big(f'g = 2 planck v thin delta k = "{found}" thin "meV"') + small(
        "y la brecha es cero"
    )


def remedy() -> str:
    return alone("Delta = sqrt(g^2 - (2 planck v thin delta k)^2)")


def verdict() -> str:
    pairs = [
        f'"{value(tag)}" -> "{value(tag, "corrected")}"'
        for tag in ("bc3_hse", "b4c3_hse")
    ]
    return big(" #h(74pt) ".join(pairs)) + small("HSE06, en meV")


def word(x: float, y: float, text: str, align: str = "left", color: str = INK) -> str:
    return level(y, 35, color, f"*{text}*", x=x, align=align)


# Charts.


def chart(xs, ys, x_title: str, y_title: str, at: float = 60) -> str:
    title = level(
        CHART.base + 86, 38, INK, f"*{x_title}*", x=(CHART.left + CHART.right) / 2
    )
    axes = film.axes(xs, ys, "", y_title, (at, 1428), CHART, 30, 30, 38)
    return axes + (title if x_title else "")


def ticks(where: Callable[[float], float], values: Sequence[int]) -> list:
    signs = [f"*{'−' if v < 0 else ''}{abs(v)}*" for v in values]
    return [(float(where(v)), name) for v, name in zip(values, signs, strict=True)]


def along(tag: str) -> np.ndarray:
    path = run(tag)["path"]
    return CHART.left + (CHART.right - CHART.left) * path / path[-1]


def volts(energy):
    return 1428 - 51 * np.asarray(energy, float)


def bends(tag: str) -> tuple[float, float]:
    """Where the path turns on the page: at K and at M."""
    x = along(tag)
    third = len(x) // 3
    return float(x[third]), float(x[2 * third])


def corners() -> str:
    left, right = bends("graphene_pbe")
    names = ("Γ", "$bold(K)$", "$bold(M)$", "Γ")
    xs = [
        (x, f"*{name}*")
        for x, name in zip((CHART.left, left, right, CHART.right), names, strict=True)
    ]
    lines = [rule(x, CHART.top, x, CHART.base, FAINT, 2) for x in (left, right)]
    title = '$bold(E - E_D) thick bold("(eV)")$'
    return "".join(lines) + chart(xs, ticks(volts, (-2, 0, 2)), "", title)


def bands(tag: str) -> str:
    data, x = run(tag), along(tag)
    energy, filled = data["bands"], int(data["filled"])
    pair = energy[:, filled - 1 : filled + 1]
    centre = pair[data["away"].argmin()].mean()
    lines = []
    for index in range(energy.shape[1]):
        main = index in (filled - 1, filled)
        points = np.column_stack([x, volts(energy[:, index] - centre)])
        style = (INK, 3.2) if main else (GREY, 2)
        lines.append((main, film.clipped(points, CHART, *style)))
    return "".join(line for _, line in sorted(lines, key=lambda line: line[0]))


def ring(at, color: str = INK) -> str:
    return circle(
        np.asarray(at, float), 8, f'fill: white, stroke: 2.4pt + rgb("{color}")'
    )


def dot(at) -> str:
    return circle(np.asarray(at, float), 8.2, f'fill: rgb("{INK}")')


def closed() -> str:
    return ring((bends("graphene_pbe")[0], 1428)) + word(515, 1399, "brecha = 0")


def box() -> str:
    x = bends("bc3_pbe")[0]
    ends = [(x - 40, 1406), (x + 40, 1406), (x + 40, 1450), (x - 40, 1450)]
    return curve(np.array([*ends, ends[0]]), INK, 2.4)


def outward(away):
    """10⁻³ Å⁻¹ from K, in the wide chart."""
    return CHART.left + (CHART.right - CHART.left) * (np.asarray(away) + 1.2) / 31.2


def wide(energy):
    return 1428 - 153 / 175 * np.asarray(energy, float)


def closer(away):
    return CHART.left + (CHART.right - CHART.left) * (np.asarray(away) + 0.25) / 4.45


def fine(energy):
    return 1428 - 153 / 32 * np.asarray(energy, float)


def near(x, y, xs: Sequence[int], ys: Sequence[int]) -> str:
    zero = rule(CHART.left, 1428, CHART.right, 1428, FAINT, 2)
    across = '$bold(k - K) thick bold("(")bold(10^(-3)) thick$Å$bold(""^(-1))bold(")")$'
    up = '$bold(E - E_D) thick bold("(meV)")$'
    return zero + chart(ticks(x, xs), ticks(y, ys), across, up, 45)


def measured() -> str:
    data = run("bc3_pbe")
    away, half = 1e3 * data["away"], gaps(data) / 2
    return "".join(
        dot((outward(k), wide(way * g)))
        for k, g in zip(away, half, strict=True)
        if k < 30
        for way in (1, -1)
    )


def hyperbola() -> str:
    found = measure("bc3_pbe")
    away = np.linspace(0, 30, 160)
    half = np.sqrt(found["square"] + (found["slope"] * away / 1e3) ** 2) / 2
    return "".join(
        curve(np.column_stack([outward(away), wide(way * half)]), "#4A4A4A", 2.4)
        for way in (1, -1)
    )


def opening() -> str:
    half = measure("bc3_pbe")["square"] ** 0.5 / 2
    x, middle = float(outward(0)), float(wide(0))
    tall = float(wide(0) - wide(half)) - 2
    ends = [
        arrow((x, middle), (x, middle + way * tall), INK, 2.2, 9) for way in (1, -1)
    ]
    gap = comma(2 * half, 1)
    return "".join(ends) + word(229, 1439, f"$bold(Delta) =$ {gap} meV")


def close() -> str:
    return word(913, 1561, "ajuste", "right", MUTED)


def pair() -> str:
    found = measure("graphene_hse")
    x = closer(1e3 * found["away"])
    return dot((x, fine(found["gap"] / 2))) + dot((x, fine(-found["gap"] / 2)))


def crossing() -> str:
    slope = measure("graphene_hse")["slope"] / 1e3
    lines = [
        curve(
            np.column_stack([closer([0, 4.2]), fine([0, way * slope * 2.1])]),
            "#5A5A5A",
            2.4,
        )
        for way in (1, -1)
    ]
    name = word(221, 1387, "$bold(K)$ de verdad", color=MUTED)
    return "".join(lines) + ring((closer(0), 1428)) + name


def road() -> str:
    x = float(closer(1e3 * measure("graphene_hse")["away"]))
    line = film.dashed((x, CHART.top), (x, CHART.base))
    return line + word(516, 1571, "el camino")


def false_gap() -> str:
    found = measure("graphene_hse")
    x, half = float(closer(1e3 * found["away"])), found["gap"] / 2
    line = rule(x, float(fine(half)), x, float(fine(-half)), INK, 3)
    gap = word(516, 1348, f"{comma(found['gap'], 1)} meV")
    return line + gap + word(181, 1559, "HSE06", color=MUTED)


def length(gap: float) -> float:
    return CHART.left + (CHART.right - CHART.left) * gap / 72


def lengths() -> str:
    base, middle = CHART.base, (CHART.left + CHART.right) / 2
    marks = [rule(CHART.left, base, CHART.right, base, INK, 2)]
    for x, name in ticks(length, (0, 20, 40, 60)):
        marks += [
            rule(x, base, x, base + 8, INK, 2),
            level(base + 33, 30, INK, name, x=x),
        ]
    return "".join(marks) + level(base + 86, 38, INK, "*brecha (meV), PBE*", x=middle)


def rectangle(right: float, middle: float, half: float) -> np.ndarray:
    left, top, base = CHART.left, middle - half, middle + half
    return np.array([(left, top), (right, top), (right, base), (left, base)])


def bar(row: int) -> str:
    system = list(NAMES)[row]
    found, middle = measure(f"{system}_pbe"), 1331 + 66.6 * row
    whole = rectangle(length(found["gap"]), middle, 13.5)
    marks = area(
        rectangle(length(min(found["artefact"], found["gap"])), middle, 13.5), "#CACACA"
    )
    marks += curve(np.array([*whole, whole[0]]), "#A6A6A6", 2)
    if found["corrected"]:
        marks += area(rectangle(length(found["corrected"]), middle, 6.8), INK)
    name = level(middle - 23, 29, MUTED, f"*{NAMES[system]}*", x=174, align="left")
    text = f"*{comma(found['corrected'], 1)}*"
    return (
        marks
        + name
        + level(middle + 10, 33, INK, text, x=whole[1][0] + 17, align="left")
    )


def legend() -> str:
    return word(915, 1492, "artefacto", "right", MUTED) + word(
        915, 1545, "$bold(Delta)$ corregida", "right"
    )


def true(gap):
    return CHART.left + (CHART.right - CHART.left) * np.asarray(gap, float) / 70


def seen(gap):
    return CHART.base - (CHART.base - CHART.top) * np.asarray(gap, float) / 70


def plane() -> str:
    gaps_shown = (0, 20, 40, 60)
    across, up = '$bold(Delta) thick bold("(meV)")$', "$bold(g)$ medida (meV)"
    return chart(ticks(true, gaps_shown), ticks(seen, gaps_shown), across, up, 67)


def equal() -> str:
    return curve(
        np.column_stack([true([0, 70]), seen([0, 70])]), GREY, 2, "(11pt, 9pt)"
    )


def lifted() -> str:
    added = measure("b4c3_hse")["artefact"]
    gap = np.linspace(0, 70, 200)
    points = np.column_stack([true(gap), seen(np.hypot(gap, added))])
    return film.clipped(points, CHART, INK, 3.2)


def control() -> str:
    top = float(seen(measure("graphene_hse")["gap"]))
    ends = [(158, top), (937, top), (937, CHART.base), (158, CHART.base)]
    return area(np.array(ends), "#E4E4E4") + word(
        915, 1512, "control: grafeno", "right"
    )


def spot(system: str) -> np.ndarray:
    found = measure(f"{system}_hse")
    return np.array([true(found["corrected"]), seen(found["gap"])])


def ours() -> str:
    names = [
        word(float(x) - 55, float(y) - 14, value(f"{system}_hse"), "center")
        for system, (x, y) in ((name, spot(name)) for name in PUBLISHED)
    ]
    return "".join([dot(spot(system)) for system in PUBLISHED] + names)


def published() -> str:
    marks = [word(189, 1328, "lo publicado", color=MUTED)]
    for system, gap in PUBLISHED.items():
        at = spot(system)
        start = np.array([float(true(gap)), at[1]])
        way = np.sign(at - start) * [1, 0]
        marks.append(arrow(start + 9 * way, at - 9 * way, MUTED, 2, 8))
        marks.append(ring(start, MUTED))
    return "".join(marks)


@lru_cache(maxsize=16)
def of(marks: Callable[..., str], *given) -> Marks:
    """One and the same callable each time, so that its picture is kept."""
    return lambda: marks(*given)


def cues(frame: int) -> list[tuple[int, int, int, Marks]]:
    """Stills as (start, stop, frames to come, marks), for the scene of `frame`."""
    if frame < BILAYER:
        scene = [
            (0, BILAYER, 18, lattice),
            (5, 112, 12, massive),
            (0, BILAYER, 18, corners),
            (10, BILAYER, 34, of(bands, "graphene_pbe")),
            (72, BILAYER, 32, closed),
        ]
    elif frame < FIT:
        scene = [
            (120, 257, 8, split),
            (0, FIT, 1, corners),
            (118, FIT, 33, of(bands, "bc3_pbe")),
            (209, FIT, 38, box),
        ]
    elif frame < CORNER:
        scene = [
            (264, 360, 8, squared),
            (351, 437, 12, fitted),
            (0, CORNER, 1, of(near, outward, wide, range(0, 31, 5), (-100, 0, 100))),
            (325, CORNER, 44, hyperbola),
            (263, CORNER, 38, measured),
            (369, CORNER, 42, opening),
            (369, CORNER, 42, close),
        ]
    elif frame < BARS:
        scene = [
            (0, BARS, 1, lattice),
            (444, 550, 13, typed),
            (538, 630, 12, artefact),
            (0, BARS, 1, of(near, closer, fine, range(5), (-20, 0, 20))),
            (531, BARS, 44, road),
            (491, BARS, 41, crossing),
            (573, BARS, 43, false_gap),
            (442, BARS, 29, pair),
        ]
    elif frame < SHIFT:
        rows = [
            (start, SHIFT, 31, of(bar, i))
            for i, start in enumerate((637, 658, 677, 698))
        ]
        scene = [
            (0, SHIFT, 1, of(settled, "b4c3")),
            (638, 766, 8, remedy),
            (0, SHIFT, 1, lengths),
            *rows,
            (722, SHIFT, 30, legend),
        ]
    else:
        scene = [
            (0, END, 1, of(settled, "b4c3")),
            (773, 897, 12, verdict),
            (815, END, 34, control),
            (0, END, 1, plane),
            (774, END, 30, equal),
            (792, END, 34, lifted),
            (863, END, 24, published),
            (841, END, 32, ours),
        ]
    return [(0, END, 20, title), *scene]


def page(frame: int) -> np.ndarray:
    moving = [(0, END, approach)] if BILAYER <= frame < CORNER else []
    return compose(frame, LAST, picture(frame), VIEW, cues(frame), moving)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [page(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("graphene", reel, __doc__, SECONDS)

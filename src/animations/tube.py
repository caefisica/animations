"""Render the reel on water in nanotubes: `python -m animations.tube [--out DIR]`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import film, tube_data, tube_sheet
from animations.film import INK, decimal
from animations.lab_page import CHART, SOFT, caption, compose, titled
from animations.marks import area, curve, rule
from animations.palette import comma
from animations.tube_data import REACH, SPAN, passage, short
from animations.tube_film import Shot, cover, eased, frame_of, picture
from animations.tube_sim import LONG, LOOK, SHORT, STRENGTHS, WELL
from animations.typeset import formula, layer, level, stamp
from animations.video import FPS, paint_all

FRAMES = 1080
FILM, FILL, LIES, LAID = 242, 300, 479, 509  # frames
ROW, STARTS = 585, (808, 864, 918, 971, 1026)
EVERY = 10.0  # ps between the counts on the last chart
VIEW = tube_sheet.VIEW
GROUND = np.array([30, 36, 44], float)
UP, DOWN, WHITE, DIM = "#F0407A", "#F2A93B", "#DDE2E9", "#98A2AE"
DYES = {
    INK: WHITE,
    SOFT: DIM,
    "#333333": "#C9CFD7",
    "#D4D6DE": "#39424D",
}


def dyed(marks: str) -> str:
    """The same marks in the light inks of the dark page."""
    for color, light in DYES.items():
        marks = marks.replace(color, light)
    return marks


@lru_cache(maxsize=1)
def title() -> str:
    now = passage(short(1.0))
    row, rate = comma(now.row, 1), round(now.rate)
    return f"H#sub[2]O dentro de nanotubos: fila de {row} y {rate} cruces/ns"


# The long tube: it fills, then the picture lies down, then the row turns over.


def filling(frame: int) -> float:
    """Time in ps while the row forms; it creeps under the title card."""
    return float(np.interp(frame, (FILM, FILL, 480, 500), (104, 108, 188, 196)))


def turning(frame: int) -> float:
    """Time in ps from the moment the row turns over."""
    if frame < ROW:
        return -1000 * REACH - (ROW - frame)
    return min(2 * (frame - ROW) - 1000 * REACH, 1000 * REACH)


def shot_at(frame: int) -> tuple[Shot, tuple[float, float]]:
    """The camera, and half the sides of the picture across and along the tube."""
    laid = eased(frame, LIES, LAID)

    def between(start: float, stop: float) -> float:
        return start + laid * (stop - start)

    whole = 0 < laid < 1 or frame <= LIES
    top, bottom = (0, 1920) if whole else (VIEW[1], VIEW[3])
    shot = Shot(between(203, 134.5), between(958, 607), laid * np.pi / 2, top, bottom)
    return shot, (between(541, 344), between(961, 412))


def long_picture(frame: int, time: float) -> np.ndarray:
    now = tube_data.run("long")
    return picture(now.water(time), now.boxes[0], LONG, shot_at(frame)[0])


def turn_time(frame: int) -> float:
    return 1000 * tube_data.turned() + turning(frame)


def long_film(frame: int) -> np.ndarray:
    """The picture, one run fading into the later one while it lies down."""
    later = eased(frame, 490, 500)
    shown = 0
    if later < 1:
        shown = (1 - later) * long_picture(frame, filling(frame))
    if later:
        shown = shown + later * long_picture(frame, turn_time(frame))
    return shown


def film_page(frame: int) -> np.ndarray:
    """The whole page while the film fills it, up to the turn into the window."""
    shot, half = shot_at(frame)
    shown = long_film(frame)
    dim = 1 - 0.31 * eased(frame, 254, 270) * (1 - eased(frame, 290, 303))
    paper = np.broadcast_to(GROUND, shown.shape)
    page = paper + cover(shot, half) * (dim * shown - paper)
    page = 253 + eased(frame, FILM, 260) * (page - 253)
    for marks, seen in (
        (film_card, min(eased(frame, 256, 266), 1 - eased(frame, 290, 299))),
        (film_name, min(eased(frame, 304, 314), 1 - eased(frame, 473, 481))),
        (
            lambda: film_count(frame),
            min(eased(frame, 304, 314), 1 - eased(frame, 473, 481)),
        ),
        (lambda: dyed(page_title()), eased(frame, 484, 500)),
    ):
        if seen:
            stamp(page, layer(marks()), seen)
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def film_card() -> str:
    under = "*agua TIP3P#h(0.5em) · #h(0.5em)nanotubo (6,6)#h(0.5em) · #h(0.5em)300 K*"
    name = level(887, 62.5, WHITE, "*DINÁMICA MOLECULAR*")
    return name + level(941, 36, DIM, under)


def film_name() -> str:
    return level(129, 55, WHITE, "*H#sub[2]O dentro de nanotubos*")


def inside(water: np.ndarray, cells: int) -> int:
    return int(tube_data.within(water, frame_of(cells)[0][:, 2].max()).sum())


def film_count(frame: int) -> str:
    time = filling(frame)
    count = inside(tube_data.run("long").water(time), LONG)
    text = f"*(6,6) · $bold(N) = {count}$ · $bold(t) =$ {comma(time, 1)} ps*"
    return level(1816, 39.5, WHITE, text)


def page_title() -> str:
    return titled(title(), 40.8, 119)


# The chart of the turns.


def cosine_y(value) -> np.ndarray:
    return 1426.5 - 133.5 * np.asarray(value, float)


def span(frame: int) -> tuple[float, float]:
    """The times in ns at the two ends of the chart."""
    now = tube_data.run("long")
    near = eased(frame, 554, 587)
    whole, close = (0, float(now.clock[-1])), tube_data.turned()
    ends = [close - REACH, close + REACH]
    return tuple(a + near * (b - a) for a, b in zip(whole, ends, strict=True))


def cosine_axes(frame: int) -> str:
    first, last = span(frame)
    wide = last - first
    step = next(s for s in (0.1, 0.2, 0.5, 1, 2, 2.5) if wide / s < 8.5)
    places = 1 if step < 1 or step == 2.5 else 0
    ticks = step * np.arange(np.ceil(first / step - 1e-6), last / step + 1e-6) + 0.0
    scale = (CHART.right - CHART.left) / wide
    xs = [
        (CHART.left + scale * (t - first), f"*{comma(t, places).removesuffix(',0')}*")
        for t in ticks
    ]
    ys = [
        (float(cosine_y(v)), f"*{name}*")
        for v, name in ((1, "1"), (0, "0"), (-1, "−1"))
    ]
    name = "$bold(chevron.l cos theta chevron.r)$"
    zero = rule(CHART.left, cosine_y(0), CHART.right, cosine_y(0), "#46505B", 1.6)
    return zero + film.axes(
        xs, ys, "$bold(t)$ (ns)", name, (62, 1428), CHART, 30, 30, 38
    )


def cosine_line(frame: int) -> str:
    now = tube_data.run("long")
    first, last = span(frame)
    until = min(last, now.clock[-1] * np.clip((frame - 514) / 39, 0, 1))
    seen = (now.clock >= first) & (now.clock <= until) & np.isfinite(now.slant)
    times, values = now.clock[seen], now.slant[seen]
    if len(times) < 2:
        return ""
    group = max(1, len(times) // 700)
    if group > 1:
        # The lowest and the highest value of each group, in the order they come.
        whole = len(times) // group * group
        rows = values[:whole].reshape(-1, group)
        both = np.sort(np.stack([rows.argmin(1), rows.argmax(1)], 1), 1)
        chosen = (both + group * np.arange(len(rows))[:, None]).ravel()
        times, values = times[chosen], values[chosen]
    x = CHART.left + (CHART.right - CHART.left) * (times - first) / (last - first)
    points = np.stack([x, cosine_y(values)], -1)
    up = values > 0
    cuts = np.flatnonzero(up[1:] != up[:-1]) + 1
    marks = [
        curve(part, UP if way[0] else DOWN, 2.4)
        for part, way in zip(np.split(points, cuts), np.split(up, cuts), strict=True)
        if len(part) > 1
    ]
    if frame >= ROW:
        at = CHART.left + (CHART.right - CHART.left) * (
            turning(frame) / 1000 + REACH
        ) / (2 * REACH)
        marks.append(rule(at, CHART.top, at, CHART.base, WHITE, 2))
    return "".join(marks)


def row_caption(frame: int) -> str:
    count = inside(tube_data.run("long").water(turn_time(frame)), LONG)
    when = round(turning(frame))
    sign = "−" if when < 0 else "+"
    return caption(f'fila de {count} · $bold(t - t_"inv") = {sign}thin {abs(when)}$ ps')


# The short tube, with weaker and weaker walls.


def stage(frame: int) -> tuple[int, float]:
    """Which strength is on, and its time in ns on the chart."""
    index = max(int(np.searchsorted(STARTS, frame, "right")) - 1, 0)
    return index, float(np.clip(0.02 * (frame - STARTS[index]), 0, SPAN))


def short_time(frame: int) -> float:
    """Time in ps of the run that is on."""
    index, time = stage(frame)
    return LOOK * tube_data.window(STRENGTHS[index]) + 1000 * time


def short_picture(frame: int) -> np.ndarray:
    now = short(STRENGTHS[stage(frame)[0]])
    shot = Shot(256, 607, np.pi / 2, VIEW[1], VIEW[3])
    return picture(now.water(short_time(frame)), now.boxes[0], SHORT, shot)


def counted(strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Time in ns and molecules inside, on the chart of a short run."""
    first = tube_data.window(strength)
    seen = short(strength).inside[first : first + round(1000 * SPAN / LOOK)]
    seen = seen[:: round(EVERY / LOOK)]
    return EVERY * np.arange(len(seen)) / 1000, seen


def count_at(time, count) -> np.ndarray:
    x = CHART.left + np.asarray(time) * (CHART.right - CHART.left) / SPAN
    return np.stack([x, 1560 - 38.8 * np.asarray(count, float)], -1)


def steps(times: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return count_at(np.repeat(times, 2)[1:], np.repeat(counts, 2)[:-1])


def count_axes() -> str:
    xs = [
        (float(count_at(t, 0)[0]), f"*{comma(t, 1).removesuffix(',0')}*")
        for t in (0, 0.2, 0.4, 0.6, 0.8, 1)
    ]
    ys = [(float(count_at(0, n)[1]), f"*{n}*") for n in (0, 2, 4, 6)]
    return film.axes(
        xs, ys, "$bold(t)$ (ns)", "$bold(N)$", (62, 1428), CHART, 30, 30, 38
    )


def count_lines(frame: int) -> str:
    index, time = stage(frame)
    times, counts = counted(STRENGTHS[index])
    until = max(2, int(np.searchsorted(times, time)))
    marks = []
    empty = np.flatnonzero(counts[:until] == 0)
    for spell in np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1):
        if len(spell):
            left = count_at(times[spell[0]], 0)[0]
            right = count_at(times[spell[-1]] + EVERY / 1000, 0)[0]
            ends = [
                (left, CHART.top),
                (right, CHART.top),
                (right, CHART.base),
                (left, CHART.base),
            ]
            marks.append(area(np.array(ends), "#403627"))
    marks += [curve(steps(*counted(s)), "#4A535E", 1.6) for s in STRENGTHS[:index]]
    marks.append(curve(steps(times[:until], counts[:until]), UP, 2.6))
    name = f"$bold(lambda) =$ *{comma(STRENGTHS[index], 2)}*"
    marks.append(level(1329, 34, WHITE, name, x=918, align="right"))
    return "".join(marks)


def short_caption(frame: int) -> str:
    index, _ = stage(frame)
    now, time = short(STRENGTHS[index]), short_time(frame)
    return caption(
        f'$bold(epsilon_"CO") times$ {comma(STRENGTHS[index], 2)} · '
        f"$bold(N) = {inside(now.water(time), SHORT)}$ · "
        f"$bold(t) =$ {comma(time / 1000, 2)} ns"
    )


# The dark page.


def note(text: str) -> str:
    return level(1190, 30.5, "#C9CFD7", text)


@lru_cache(maxsize=1)
def cues() -> list[tuple]:
    long, (strong, weak) = (
        tube_data.run("long"),
        (
            passage(short(STRENGTHS[0])),
            passage(short(STRENGTHS[-1])),
        ),
    )
    count = len(tube_data.turns(long.slant))
    told = f"{count} " + ("inversión" if count == 1 else "inversiones")
    mean = decimal(float(np.nanmean(np.abs(long.slant))), 2)
    size, depth = decimal(WELL[0], 4), decimal(WELL[1], 4)
    well = (
        'V_"CO" (r) = 4 epsilon_"CO" [(sigma\\/r)^12 - (sigma\\/r)^6], '
        f'quad sigma = {size} "nm"'
    )
    weakest = decimal(STRENGTHS[-1], 2)
    ends = FRAMES + 60
    plain = [
        (LAID - 40, ends, 1, page_title()),
        (
            512,
            660,
            10,
            formula(1060, 46, INK, "cos theta = (bold(mu) dot hat(bold(z)))/(abs(bold(mu)))")
            + note(f"{told} en {round(float(long.clock[-1]))} ns"),
        ),
        (
            661,
            804,
            10,
            formula(1060, 46, INK, f"abs(chevron.l cos theta chevron.r) = {mean}")
            + note(f"${well}$"),
        ),
        (806, 956, 12, formula(1060, 52, INK, 'epsilon_"CO" -> thin lambda thin epsilon_"CO"')
            + note(f'$epsilon_"CO" = {depth} "kJ/mol", quad lambda = {decimal(1, 2)} -> {weakest}$')),
        (958, ends, 10, formula(1060, 46, INK, f'P(N = 0) = {decimal(weak.empty, 2)} quad "a" quad lambda = {weakest}')
            + note(f"$chevron.l N chevron.r$: {comma(strong.row, 1)} → {comma(weak.row, 1)}#h(1.6em)cruces/ns: {round(strong.rate)} → {round(weak.rate)}")),
        (806, ends, 12, count_axes()),
    ]  # fmt: skip
    return [(a, b, ramp, dyed(marks).__str__) for a, b, ramp, marks in plain]


MOVING = (
    (LAID, 806, row_caption),
    (LAID, 806, cosine_axes),
    (512, 806, cosine_line),
    (806, FRAMES + 60, short_caption),
    (807, FRAMES + 60, count_lines),
)


def dark_page(frame: int) -> np.ndarray:
    moving = [(a, b, lambda now, draw=draw: dyed(draw(now))) for a, b, draw in MOVING]
    weaker = eased(frame, 799, 810)
    shown = 0
    if weaker < 1:
        shown = (1 - weaker) * long_picture(frame, turn_time(frame))
    if weaker:
        shown = shown + weaker * short_picture(frame)
    box = shown[:, VIEW[0] : VIEW[2]]
    return compose(frame, FRAMES, (box, 1), VIEW, cues(), moving, paper=GROUND)


def page(frame: int) -> np.ndarray:
    if frame < FILM:
        return compose(
            frame,
            FILM,
            (tube_sheet.sheet(frame), 1),
            VIEW,
            tube_sheet.cues(title()),
            tube_sheet.MOVING,
        )
    return film_page(frame) if frame < LAID else dark_page(frame)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [page(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


def main() -> None:
    film.command("tube", reel, __doc__, FRAMES / FPS, crf=21)


if __name__ == "__main__":
    main()

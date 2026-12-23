"""Where the potassium around a hybrid duplex stays."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from animations import duplex_data as data
from animations import duplex_page as sheet
from animations import duplex_view as view
from animations import film
from animations.duplex_page import BOX, GREY, RED, ramp
from animations.marks import curve, rule
from animations.palette import comma
from animations.typeset import level
from animations.video import FPS, paint_all

FRAMES = 840
AROUND, TOUCH = 450, 690  # hard cuts
MAP_IN = 228, 262
SLOW = 4  # frames for each place kept, so that the ions drift and do not blink
FAR = 25.0  # Å in one step: the ion left by one face of the box and came in by another
SYSTEMS = {"hybrid": ("OL15", "#C24E1C"), "soft": ("cargas × 0,75", "#2C6CA8")}
SIZES = {"K": (1.65, "#7547AC"), "CL": (1.1, "#2F8A57")}  # Å
ALONG, AWAY = np.linspace(-26, 26, 105), np.linspace(0, 16, 65)  # Å
REACH = np.linspace(2, 11.5, 96)  # Å
TOP = 6.2  # g(r) at the upper edge
BLOCKS = 4  # equal parts of the run that give the error
VIOLET = LinearSegmentedColormap.from_list(
    "potassium", ["#EFE8D8", "#D6CADF", "#9C7BC0", "#5B2E8C", "#2E1650"]
)


def ions(kind: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Places of the ions, and how much of each to draw."""
    run = sheet.duplex("hybrid").ions[kind]
    at, part = divmod(frame / SLOW, 1)
    here, there = run[int(at)], run[int(at) + 1]
    jumps = np.linalg.norm(there - here, axis=-1) > FAR
    places = here + part * (there - here)
    places[jumps] = (here if part < 0.5 else there)[jumps]
    return places, np.where(jumps, abs(1 - 2 * part), 1.0)


def scene(frame: int) -> np.ndarray:
    grown = ramp(frame, 186, 230)
    run, stage = sheet.duplex("hybrid"), sheet.stage()
    places = sheet.blend(run.chain, frame, SLOW * (len(run.chain) - 1) + 1)
    stage.view.clear()
    stage.view.cartoon(run, places, (view.GOLD,) * 2, ("#C9C1B2",) * 2)
    for kind, (radius, color) in SIZES.items():
        at, seen = ions(kind, frame)
        for part in np.unique(seen):
            stage.view.balls(at[seen == part], max(part, 0.02) * radius, color)
    return stage.shot(frame, 4.9 + 0.35 * grown, (358, 421 - 98 * grown))


def on_map(along, away) -> np.ndarray:
    x = np.interp(along, ALONG[[0, -1]], (BOX.left, BOX.right))
    return np.stack([x, np.interp(away, AWAY[[0, -1]], (BOX.base, BOX.top))], -1)


@lru_cache(maxsize=1)
def density() -> np.ndarray:
    """The map of potassium as a picture of the size of the chart."""
    seen = data.cloud(sheet.duplex("hybrid"), ALONG, AWAY)
    # Bins on the axis hold almost no volume, and their noise would set the scale.
    shade = np.clip(seen / np.percentile(seen[:, 8:], 99.2), 0, 1) ** 0.8
    colors = (255 * VIOLET(shade.T[::-1])[..., :3]).astype(np.uint8)
    size = int(BOX.right - BOX.left), int(BOX.base - BOX.top)
    return np.asarray(
        Image.fromarray(colors).resize(size, Image.Resampling.NEAREST), float
    )


def name() -> str:
    return sheet.title("Atmósfera iónica", 91)


def facts() -> str:
    kinds = {kind: at.shape[1] for kind, at in sheet.duplex("hybrid").ions.items()}
    salt = f"{kinds['K']} K#super[+], {kinds['CL']} Cl#super[−], 150#h(0.17em)mM"
    return sheet.under(sheet.SEQUENCE, salt, sheet.length("hybrid"), size=27)


def words() -> str:
    count = f"{len(sheet.duplex('hybrid').chain):,}".replace(",", "#h(0.17em)")
    return (
        sheet.heading("Densidad de K#super[+] en el marco del dúplex")
        + sheet.red(
            "coordenadas cilíndricas: eje de la hélice y distancia a él", 922, 25.7
        )
        + sheet.pair(
            f"fondo: {count} fotogramas",
            "círculos: fotograma actual",
            988,
            31,
            GREY,
            40,
        )
    )


def map_axes() -> str:
    xs = [(on_map(at, 0)[0], str(at).replace("-", "−")) for at in range(-20, 21, 10)]
    ys = [(on_map(0, at)[1], str(at)) for at in range(0, 17, 2)]
    return sheet.chart(
        xs, ys, "a lo largo del eje (Å)", "distancia al eje (Å)", ground=False
    )


def lay_map(page: np.ndarray, frame: int) -> None:
    seen = ramp(frame, *MAP_IN)
    if not seen:
        return
    box = page[int(BOX.top) : int(BOX.base), int(BOX.left) : int(BOX.right)]
    box += seen * (density() - box)
    sheet.lay(page, map_axes, seen)
    at, whole = ions("K", frame)
    away = np.hypot(at[:, 0], at[:, 1])
    inside = (np.abs(at[:, 2]) < ALONG[-1]) & (away < AWAY[-1]) & (whole > 0.5)
    drawn = sheet.Dots(
        (int(BOX.left) - 9, int(BOX.top) - 9, int(BOX.right) + 9, int(BOX.base) + 9)
    )
    drawn.add(on_map(at[inside, 2], away[inside]), 6.5, "#FFFFFF", 1, rim="#5B2E8C")
    drawn.stamp(page, seen)


@lru_cache(maxsize=2)
def around(name: str) -> np.ndarray:
    return data.radial(sheet.duplex(name), REACH)


def peak(values: np.ndarray, low: float, high: float) -> str:
    """Distance of the highest value between two distances, in words."""
    middle = (REACH[1:] + REACH[:-1]) / 2
    inside = (middle > low) & (middle < high)
    return comma(middle[inside][values[inside].argmax()], 1)


def on_chart(far, value) -> np.ndarray:
    x = np.interp(far, REACH[[0, -1]], (BOX.left, BOX.right))
    return np.stack([x, np.interp(value, (0, TOP), (BOX.base, BOX.top))], -1)


def chart() -> str:
    xs = [(on_chart(at, 0)[0], str(at)) for at in range(2, 11, 2)]
    ys = [(on_chart(2, at)[1], str(at)) for at in range(7)]
    axes = sheet.chart(xs, ys, "distancia P#h(0.1em)⋯#h(0.1em)K#super[+] (Å)", "$g(r)$")
    even = on_chart(2, 1)[1]
    return axes + rule(BOX.left, even, BOX.right, even, "#CFC7B4", 1.6)


def line(name: str) -> str:
    middle = (REACH[1:] + REACH[:-1]) / 2
    return curve(on_chart(middle, around(name)), SYSTEMS[name][1], 3.4)


def hard() -> str:
    return line("hybrid")


def soft() -> str:
    text, color = SYSTEMS["soft"]
    return line("soft") + level(1203, 34, color, text, x=887, align="right")


def tag() -> str:
    text, color = SYSTEMS["hybrid"]
    return level(1125, 34, color, text, x=887, align="right")


def peaks() -> str:
    first, second = (peak(around("hybrid"), *span) for span in ((3, 4.5), (5, 7.2)))
    return (
        sheet.heading("$g(r)$ del fósforo al potasio")
        + sheet.red(f"máximo en {first} Å: contacto directo", 931, 44.7)
        + sheet.note(f"segundo máximo en {second} Å: separado por una agua", 993, 33.7)
        + chart()
    )


def counted(name: str) -> str:
    """Mean number of ions that touch the phosphates, with its error."""
    run = sheet.duplex(name)
    values = data.touching(run)
    mean, error = comma(values.mean(), 2), comma(data.spread(values, BLOCKS), 2)
    return f'$"{mean}" plus.minus "{error}"$'


def touching() -> str:
    both = (f"{SYSTEMS[name][0]}: {counted(name)}" for name in SYSTEMS)
    block = sheet.duplex("hybrid").times[-1] / BLOCKS
    return (
        sheet.heading("K#super[+] a menos de 4#h(0.17em)Å de los 18 fosfatos")
        + sheet.pair(*both, 927, 41, RED, 70)
        + sheet.note(
            f"error por bloques de {block:.0f}#h(0.17em)ns", 991, 41
        )
        + chart()
        + tag()
    )


def paint(frame: int) -> np.ndarray:
    page = sheet.blank()
    page[: sheet.PANEL[1]] = scene(frame)
    if frame < AROUND:
        sheet.opening(page, frame, name, facts, words)
        lay_map(page, frame)
    elif frame < TOUCH:
        sheet.lay(page, peaks, 1)
        sheet.lay(page, hard, ramp(frame, AROUND - 6, AROUND + 14))
    else:
        sheet.lay(page, touching, 1)
        sheet.lay(page, hard, 1)
        sheet.lay(page, soft, ramp(frame, TOUCH + 12, TOUCH + 34))
    return sheet.finish(page)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return sheet.each(paint, frames)


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("duplex-ions", reel, __doc__, FRAMES / FPS)

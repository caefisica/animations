"""Phonons of a two-dimensional argon crystal, from molecular dynamics."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from animations import canvas, film, phonon_lines, typeset
from animations import phonon_sim as sim
from animations.canvas import between
from animations.film import INK, Frame, axes, decimal, vertical
from animations.marks import circle, curve, rule
from animations.palette import comma
from animations.typeset import formula, level
from animations.video import paint_all

SECONDS = 30
FOLDER = Path("media/phonons")
CAPTION = "#6A6A6A"
FAINT = "#D9D9D9"
TRANSVERSE, LONGITUDINAL = "#4C72B0", "#C44E52"
COLORS = TRANSVERSE, LONGITUDINAL
NAMES = "TA", "LA"
WHITE = tuple(int(part) for part in canvas.PAPER)

CHART = Frame(158, 938, 1275, 1581)
HERTZ = 191.4  # px in a THz
GAMMA, EDGE, CORNER, END = 158, 442.5, 607.5, 938  # Γ, M, K and Γ on the chart
ATOMS_AT, ATOMS_APART = (229.5, 786), 24.2
SWELL = 3  # times the atoms' displacements are drawn

ZONE_AT, ZONE_RADIUS, ZONE_LIFT, ZONE_TILT = (540, 708), 349.5, 152.1, 27.9
MAPPED, WARM = 4, 6  # the runs behind the map and the atoms: 10 K and 20 K

# Frames at which the ridges and the lives move on to the next temperature.
SWITCHES = 600, 628, 655, 683, 711, 738, 766, 793, 821, 848
RIDGE_AT, RIDGE_BACK, RIDGE_ALONG = (267, 781.5), (-168, -334.5), (349, -34)
RIDGE_HEIGHT, RIDGE_FULL = 150, 90.0  # px, and the density over kT in ps drawn so high
RIDGE_POWER = 0.6  # below 1, so the weak peaks of the warm crystal still show
DECADE_X, DECADE_Y = 477, 73.2


@lru_cache(maxsize=1)
def runs() -> list[dict[str, np.ndarray]]:
    return phonon_lines.load(FOLDER)


@lru_cache(maxsize=1)
def lines() -> list[phonon_lines.Lines]:
    return phonon_lines.fitted(FOLDER)


def lives(run: int) -> str:
    """The median life of all the modes of a run."""
    life = float(np.median(lines()[run].lives))
    return f"{life:.0f}" if life > 10 else comma(life, 1)


def cooling(branch: int) -> float:
    """The exponent of the life's fall with temperature, from 5 to 30 K."""
    chosen = [each for each in lines() if 4 < each.temperature < 32]
    heats = np.array([each.temperature for each in chosen])
    return phonon_lines.power(
        heats, np.array([np.median(each.lives[:, branch]) for each in chosen])
    )


def shortening(branch: int) -> float:
    """The exponent of the life's fall with |k| below 3 nm⁻¹, from 20 to 40 K."""
    chosen = [each for each in lines() if each.temperature > 18]
    return float(
        np.mean([
            phonon_lines.power(each.waves[near], each.lives[near, branch])
            for each in chosen
            for near in [each.waves < 3]
        ])
    )  # fmt: skip


@lru_cache(maxsize=1)
def along() -> np.ndarray:
    """Page x of every wave vector on the route Γ-M-K-Γ."""
    half, third = sim.SIDE // 2, sim.SIDE // 3
    return np.concatenate([
        np.linspace(GAMMA, EDGE, half, endpoint=False),
        np.linspace(EDGE, CORNER, third // 2, endpoint=False),
        np.linspace(CORNER, END, third + 1),
    ])  # fmt: skip


@lru_cache(maxsize=1)
def route_stars() -> np.ndarray:
    star = sim.stars()[0].reshape(sim.SIDE, sim.SIDE)
    return star[tuple(sim.route().T)]


def branches() -> np.ndarray:
    """Harmonic frequencies on the route, by wave vector and branch."""
    row, column = sim.route().T
    return sim.modes(sim.grid()[row, column], sim.rest())[0]


# The words, and when they come and go.


def heading() -> str:
    title = f"Ar 2D: un fonón vive {lives(0)} ps a 1 K y {lives(-1)} ps a 40 K"
    return level(118, 42.9, INK, title) + rule(72, 171, 1008, 171, "#E0E0E0", 1.5)


def note(body: str, size: float = 31.7) -> str:
    return level(1190, size, INK, body)


@lru_cache(maxsize=1)
def words() -> list[tuple[int, int, int, int, str]]:
    potential = "V(r) = 4 epsilon thin [(sigma/r)^12 - (sigma/r)^6]"
    argon = "$sigma$ = 0,3401 nm, #h(0.3em) $epsilon\\/k_B$ = 117,7 K, #h(0.3em) 48 × 48 átomos"
    motion = (
        "omega^2 upright(bold(e)) = upright(sans(D))(upright(bold(k))) upright(bold(e))"
    )
    matrix = (
        "m thin upright(sans(D))(upright(bold(k))) = sum_upright(bold(R)) upright(sans(K))(upright(bold(R))) "
        "(1 - cos upright(bold(k)) dot upright(bold(R)))"
    )
    modes = (
        "sqrt(N) thin q_s (upright(bold(k)), t) = sqrt(m) script(sum)_l upright(bold(e))_s^* (upright(bold(k))) dot upright(bold(v))_l (t) "
        "upright(e)^(-upright(i) upright(bold(k)) dot upright(bold(R))_l)"
    )
    power = "Phi_s (upright(bold(k)), omega) = abs(stretch(integral, size: #1.55em) q_s (upright(bold(k)), t) thin upright(e)^(upright(i) omega t) dif t)^2"
    peak = "Phi prop 1/(1 + [(omega - omega_0)\\/gamma]^2), quad tau = 1/(2 gamma)"
    close = 'a 1 K: $|f_0\\/f_"arm" - 1|$ < 0,5 %'
    colder = [decimal(cooling(branch), 2) for branch in range(2)]
    longer = [decimal(shortening(branch), 2) for branch in range(2)]
    return [
        (0, 14, 887, 899, heading()),
        (7, 14, 75, 82, formula(1066, 42.9, INK, potential)),
        (7, 14, 75, 82, note(argon)),
        (91, 97, 172, 177, formula(1062, 50, INK, motion)),
        (91, 97, 172, 177, formula(1184, 36.1, INK, matrix)),
        (184, 193, 243, 254, level(586, 55.8, INK, "*DINÁMICA MOLECULAR*")),
        (184, 193, 243, 254, level(672, 32.9, CAPTION, "*densidad espectral de energía #h(0.25em) · #h(0.25em) modos normales*")),
        (262, 268, 351, 357, formula(1062, 44.5, INK, modes)),
        (262, 268, 351, 357, note("NVE, $Delta t$ = 4 fs, 8 ns por temperatura")),
        (364, 370, 446, 452, formula(1060, 43, INK, power)),
        (364, 370, 446, 452, note(close)),
        (460, 466, 545, 551, formula(1062, 45.5, INK, peak)),
        (460, 466, 545, 551, note("432 modos por temperatura", 29.8)),
        (564, 569, 701, 706, formula(1060, 52.9, INK, "tau prop T^(-m)")),
        (564, 569, 701, 706, note(f"TA: $m = {colder[0]}$ #h(1em) LA: $m = {colder[1]}$ #h(0.4em) (5–30 K)", 33.1)),
        (722, 728, 887, 899, formula(1062, 53.4, INK, "tau prop |k|^(-n)")),
        (722, 728, 887, 899, note(f"$|upright(bold(k))|$ < 3 nm#super[−1], 20–40 K: #h(0.3em) TA $n = {longer[0]}$ #h(0.5em) LA $n = {longer[1]}$", 31)),
        (705, 707, 887, 899, slope_guide()),
        (2, 14, 243, 254, frequency_axes()),
        (257, 268, 543, 554, frequency_axes() + dashed_branches()),
        (300, 304, 543, 554, level(1318, 31.6, "#4C4C4C", f"*SED a {comma(lines()[MAPPED].temperature, 1)} K*", x=921, align="right")),
        (75, 81, 243, 254, branch_names()),
        (556, 568, 887, 899, life_axes()),
    ]  # fmt: skip


def frequency_axes() -> str:
    ticks = [(CHART.base - HERTZ * f, f"*{name}*") for f, name in ((0, "0"), (0.5, "0,5"), (1, "1"), (1.5, "1,5"))]  # fmt: skip
    stops = zip((GAMMA, EDGE, CORNER, END), ("Gamma", "upright(M)", "upright(K)", "Gamma"))  # fmt: skip
    return (
        "".join(rule(x, CHART.top, x, CHART.base, FAINT, 2) for x in (EDGE, CORNER))
        + axes([(x, "") for x in (GAMMA, EDGE, CORNER, END)], ticks, frame=CHART)
        + "".join(level(1620, 35, INK, f"$bold({name})$", x=x) for x, name in stops)
        + vertical((58, 1430), 38.9, "*_f_ (THz)*")
    )


def branch_names() -> str:
    return "".join(
        level(y, 35, color, f"*{name}*", x=224, align="left")
        for y, color, name in zip((1535, 1423), COLORS, NAMES)
    )


def branch_curve(branch: int, stop: float = END) -> np.ndarray:
    """A dispersion branch in page pixels, drawn from the left as far as `stop`."""
    x = np.linspace(GAMMA, stop, 200)
    return np.stack(
        [x, CHART.base - HERTZ * np.interp(x, along(), branches()[:, branch])], axis=1
    )


def dashed_branches() -> str:
    return "".join(
        curve(branch_curve(branch), COLORS[branch], 2, "(8pt, 6pt)")
        for branch in range(2)
    )


def life_at(waves: np.ndarray, lives: np.ndarray) -> np.ndarray:
    """Page positions of modes on the chart of life against |k|."""
    x = 406.5 + DECADE_X * np.log10(waves)
    return np.stack([x, 1530 - DECADE_Y * np.log10(lives)], axis=-1)


def life_axes() -> str:
    ticks = [(life_at(1, 10.0**n)[1], f"$10^{n}$") for n in range(4)]
    minor = [life_at(k / 10 if k < 10 else k - 9, 1)[0] for k in (*range(4, 10), *range(11, 19), 21)]  # fmt: skip
    limit = life_at(1, phonon_lines.RESOLVED)[1]
    legend = "".join(
        level(y, 35, color, f"*{name}*", x=886)
        for y, color, name in zip((1318, 1360), COLORS, NAMES)
    )
    return (
        axes([(life_at(1, 1)[0], ""), (life_at(10, 1)[0], "")], ticks, frame=CHART)
        + "".join(rule(x, CHART.base, x, CHART.base + 5, INK, 1.5) for x in minor)
        + "".join(
            level(1624, 29, INK, f"$10^{n}$", x=life_at(10.0**n, 1)[0]) for n in (0, 1)
        )
        + level(1678, 38, INK, "$bold(|k|)$ *(nm#super[−1])*", x=548)
        + vertical((67, 1429), 39.3, "$tau$ *(ps)*")
        + rule(CHART.left, limit, CHART.right, limit, "#BDBDBD", 2)
        + legend
    )


def slope_guide() -> str:
    """A dashed line falling as the inverse square of |k|."""
    x = np.array([330.0, 655.0])
    y = 1401 + 2 * DECADE_Y / DECADE_X * (x - x[0])
    return curve(np.stack([x, y], axis=1), INK, 2, "(9pt, 7pt)") + level(
        1407, 31, INK, "$k^(-2)$", x=440
    )


# The drawings that move.


def dots(
    page: np.ndarray, at: np.ndarray, radius: float, colors: np.ndarray, opacity: float
) -> None:
    """Paint discs in the order given on the upper half of the page, in place."""
    top, bottom, fine = 300, 960, 3
    under = page[top:bottom]
    sheet = Image.fromarray(np.rint(under).astype(np.uint8))
    sheet = sheet.resize((1080 * fine, (bottom - top) * fine), Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(sheet)
    for (x, y), color in zip(fine * (at - [0, top]), colors):
        box = (x - fine * radius, y - fine * radius, x + fine * radius, y + fine * radius)  # fmt: skip
        pen.ellipse(box, fill=tuple(color))
    under += opacity * (np.asarray(sheet.reduce(fine), float) - under)


def crystal(page: np.ndarray, frame: int) -> None:
    """Some atoms of the crystal at 20 K; they pale when the titles come."""
    run = runs()[WARM]
    shift = run["atoms"][min(frame, sim.SNAPS - 1)].reshape(2, -1)
    cells = np.indices((sim.ATOMS_SEEN, sim.ATOMS_SEEN)).reshape(2, -1)
    place = sim.CELL.T @ cells + SWELL * shift / float(run["spacing"])
    at = np.array(ATOMS_AT) + ATOMS_APART * place.T * [1, -1]
    grey = round(17 + 190 * between(frame, 184, 193))
    opacity = between(frame, 0, 14) - between(frame, 243, 254)
    dots(page, at, 7.5, np.full((len(at), 3), grey), opacity)


def zone_view(waves: np.ndarray, lift: np.ndarray | float, frame: float) -> np.ndarray:
    """Page positions of wave vectors in 1/spacing, raised by a frequency."""
    turn = np.radians(-31.9 - (frame - 275) / 6)
    scale = ZONE_RADIUS / (4 * np.pi / 3)
    across = scale * (waves[..., 0] * np.cos(turn) - waves[..., 1] * np.sin(turn))
    away = scale * (waves[..., 0] * np.sin(turn) + waves[..., 1] * np.cos(turn))
    y = ZONE_AT[1] - np.sin(np.radians(ZONE_TILT)) * away - ZONE_LIFT * lift
    return np.stack([ZONE_AT[0] + across, y, away], axis=-1)


def zone_floor(frame: int) -> str:
    angles = np.radians(60 * np.arange(7))
    corners = 4 * np.pi / 3 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    middle = (corners[0] + corners[-2]) / 2
    marks = curve(zone_view(corners, 0, frame)[:, :2], INK, 2)
    for wave, name in ((0 * middle, "Gamma"), (middle, "upright(M)"), (corners[0], "upright(K)")):  # fmt: skip
        x, y, _ = zone_view(wave, 0, frame)
        marks += circle((x, y), 4.2, f'fill: rgb("{INK}")')
        marks += level(y + 42, 35, INK, f"$bold({name})$", x=x + 27)
    return marks


@lru_cache(maxsize=1)
def measured() -> tuple[np.ndarray, np.ndarray]:
    """Every wave vector of the crystal, and its two frequencies at 1 K."""
    found = np.concatenate([np.zeros((1, 2)), lines()[0].frequencies])
    return sim.grid().reshape(-1, 2), found[sim.stars()[0]]


def zone(page: np.ndarray, frame: int) -> None:
    """The measured frequencies over the Brillouin zone, far points first."""
    fade = between(frame, 257, 268) - between(frame, 543, 554)
    typeset.stamp(page, typeset.layer(zone_floor(frame)), fade)
    waves, frequencies = measured()
    spots, tints = [], []
    for branch, (come, up, top) in enumerate(((280, 290, 356), (362, 376, 446))):
        shown = between(frame, come, come + 7)
        if not shown:
            continue
        at = zone_view(waves, frequencies[:, branch] * between(frame, up, top), frame)
        far = 0.25 + 0.25 * at[:, 2:] / ZONE_RADIUS
        color = np.array(list(bytes.fromhex(COLORS[branch][1:])))
        spots.append(at)
        tints.append(canvas.PAPER + shown * (1 - far) * (color - canvas.PAPER))
    if spots:
        at, tint = np.concatenate(spots), np.concatenate(tints)
        order = np.argsort(-at[:, 2], kind="stable")
        dots(page, at[order, :2], 3.9, np.rint(tint[order]).astype(int), fade)


@lru_cache(maxsize=1)
def density_map() -> np.ndarray:
    """The spectral energy density at 10 K on the chart of frequencies."""
    density = runs()[MAPPED]["short"].sum(axis=1)[route_stars()]
    density[route_stars() == 0] = 0
    x = np.arange(GAMMA, END) + 0.5
    column = np.abs(x[:, None] - along()).argmin(axis=1)
    y = np.arange(CHART.top, CHART.base) + 0.5
    channel = np.rint((CHART.base - y) / HERTZ * sim.SHORT * sim.SAMPLE * sim.STEP)
    channel = np.minimum(channel.astype(int), density.shape[1] - 1)
    density /= np.maximum(density.max(axis=1, keepdims=True), 1e-9)
    share = density[column][:, channel].T ** 0.5
    return canvas.PAPER * (1 - 0.92 * share[..., None])


def warmth(frame: int) -> float:
    """Which run is on show; between two whole numbers it moves from one to the next."""
    last = len(SWITCHES) - 1
    return sum(
        between(frame, switch - 13, switch + (32 if n == last else 13))
        for n, switch in enumerate(SWITCHES)
    )


def midway(values: list[np.ndarray], place: float) -> np.ndarray:
    low = min(int(place), len(values) - 2)
    return values[low] + (place - low) * (values[low + 1] - values[low])


@lru_cache(maxsize=1)
def profiles() -> list[np.ndarray]:
    """Peak heights in px on the route, by run, wave vector and channel."""
    out = []
    for run in runs():
        density = run["long"].sum(axis=1)[route_stars()].astype(float)
        density[route_stars() == 0] = 0
        out.append(
            RIDGE_HEIGHT * np.minimum((density / RIDGE_FULL) ** RIDGE_POWER, 1.1)
        )
    return out


def ridges(page: np.ndarray, frame: int) -> None:
    """A spectrum per wave vector; the paper under each hides the ones behind."""
    heights = midway(profiles(), warmth(frame)) * between(frame, 558, 594)
    opacity = between(frame, 556, 574) - between(frame, 887, 899)
    top, bottom, fine = 200, 800, 3
    sheet = Image.new("RGB", (1080 * fine, (bottom - top) * fine), WHITE)  # fmt: skip
    pen = ImageDraw.Draw(sheet)
    hertz = np.arange(heights.shape[1]) / (sim.LONG * sim.SAMPLE * sim.STEP)
    kept = hertz <= 1.6
    floor = np.array(RIDGE_AT) - [0, top] + hertz[kept, None] * RIDGE_ALONG
    shares = (along() - GAMMA) / (END - GAMMA)
    for share, height in zip(shares[::-1], heights[::-1]):
        base = floor + share * np.array(RIDGE_BACK)
        line = base - np.stack([0 * height[kept], height[kept]], axis=1)
        corners = np.concatenate([line, base[::-1] + [0, 1]])
        pen.polygon([tuple(fine * at) for at in corners], fill=WHITE)  # fmt: skip
        pen.line([tuple(fine * at) for at in line], fill=(17, 17, 17), width=6, joint="curve")  # fmt: skip
    under = page[top:bottom]
    under += opacity * (np.asarray(sheet.reduce(fine), float) - under)


@lru_cache(maxsize=1)
def ridge_axes() -> str:
    start, back, step = map(np.array, (RIDGE_AT, RIDGE_BACK, RIDGE_ALONG))
    front = start + [0, 6]
    marks = rule(*front, *(front + 1.6 * step), INK, 2)
    for f in (0, 0.5, 1, 1.5):
        x, y = front + f * step
        marks += rule(x, y, x, y + 9, INK, 2)
        marks += level(
            y + 30 - 9 * f,
            27,
            INK,
            f"*{comma(f, 1) if f % 1 else int(f)}*",
            x=x,
        )
    for share, name in ((0, "Gamma"), (0.365, "upright(M)"), (0.577, "upright(K)"), (1, "Gamma")):  # fmt: skip
        x, y = start + share * back + [-34, -1]
        marks += level(y, 33, INK, f"$bold({name})$", x=x)
    return marks + level(777, 31, INK, "*_f_ (THz)*", x=762)


def life_dots(frame: int) -> str:
    """The life of every mode; hollow where the run is too short to tell."""
    place = warmth(frame)
    fitted = lines()
    waves = midway([each.waves for each in fitted], place)
    logs = midway([np.log10(each.lives) for each in fitted], place)
    marks = []
    for branch, color in enumerate(COLORS):
        for (x, y), log in zip(life_at(waves, 10 ** logs[:, branch]), logs[:, branch]):
            if not CHART.top <= y <= CHART.base:
                continue
            hollow = 10**log > phonon_lines.RESOLVED
            style = f'stroke: 1.2pt + rgb("{color}")' if hollow else f'fill: rgb("{color}")'  # fmt: skip
            marks.append(circle((x, y), 3, style))
    return "".join(marks)


def captions(frame: int) -> str:
    """The grey line under the drawing. The later ones change on a frame."""
    if frame < 255:
        time = comma(frame * sim.SNAP * sim.STEP, 1)
        return level(990, 36.4, CAPTION, f"*Ar · red triangular · _T_ = 20 K · _u_ × {SWELL} · _t_ = {time} ps*")  # fmt: skip
    if frame < 555:
        return level(992, 37.5, CAPTION, "$bold(f(k_x, k_y))$ *medida a 1 K · 2304 vectores* $bold(k)$")  # fmt: skip
    heat = lines()[sum(frame >= switch for switch in SWITCHES)].temperature
    return level(991, 36.9, CAPTION, f"*SED*$bold(\\/k_B T)$ *a lo largo de Γ-M-K-Γ* $bold(dot.c)$ *_T_ = {comma(heat, 1)} K*")  # fmt: skip


def moving(frame: int) -> list[tuple[float, str]]:
    """Marks that change from frame to frame, with their opacity."""
    first = between(frame, 0, 14) - between(frame, 176, 184)
    out = [(1 - between(frame, 887, 899) if frame >= 255 else first, captions(frame))]
    if frame < 254:
        stop = GAMMA + 1 + (END - GAMMA - 1) * between(frame, 10, 160)
        drawn = "".join(curve(branch_curve(b, stop), COLORS[b], 3.5) for b in range(2))
        out.append((1 - between(frame, 243, 254), drawn))
    if frame > 556:
        fade = between(frame, 556, 568) - between(frame, 887, 899)
        out += [(fade, ridge_axes()), (fade, life_dots(frame))]
    return out


def painted(frame: int) -> np.ndarray:
    page = np.broadcast_to(canvas.PAPER, (1920, 1080, 3)).copy()
    if frame < 254:
        crystal(page, frame)
    elif 257 < frame < 554:
        zone(page, frame)
        share = between(frame, 308, 356) - between(frame, 543, 554)
        under = page[CHART.top : CHART.base, GAMMA:END]
        under += share * (density_map() - under)
    elif frame > 556:
        ridges(page, frame)
    for start, seen, leaving, gone, marks in words():
        opacity = between(frame, start, seen) - between(frame, leaving, gone)
        if opacity > 0:
            typeset.stamp(page, film.still(marks), opacity)
    for opacity, marks in moving(frame):
        if opacity > 0:
            typeset.stamp(page, typeset.layer(marks), opacity)
    return np.rint(page).astype(np.uint8)


def render(frames: list[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: list[int]):
    words(), measured(), density_map(), profiles()
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("phonons", reel, __doc__, SECONDS)

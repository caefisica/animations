"""Render the reel on a hundred argon atoms: `python -m animations.cluster`."""

from collections.abc import Iterator, Sequence
from functools import lru_cache

import numpy as np

from animations import cluster_sim as sim
from animations import film, typeset
from animations.canvas import between
from animations.video import paint_all

FRAMES = sim.FRAMES
SECONDS = FRAMES // 30
INK = "#C8D2D4"

# The camera looks slightly down at the middle of the box, turns and backs off.
LENS = 4140  # px
MIDDLE = np.array([540, 960])
DOWN = 0.19  # radians
AWAY = (0, 120, 200, 240, 330, 440, 520, 700, 750)
DISTANCE = (12.4, 13.8, 18, 19.8, 21.5, 26, 28.5, 34, 34.9)  # nm
# From the van der Waals radius to half of sigma, so that the gas looks thinner.
RADIUS = (0.19, 0.168)  # nm
SHRINK = (60, 330)

STATES = [("sólido", 0, 218), ("líquido", 218, 438), ("gaseoso", 438, None)]
SWAP = 27  # frames

OCHRE = np.array([[120, 92, 3], [148, 111, 2], [176, 132, 1], [226, 168, 0], [255, 202, 0]])  # fmt: skip
ROWS = (0, 135, 300, 450, 600, 1350, 1500, 1695, 1770, 1830, 1905, 1920)
GREEN = (36, 41, 51, 55, 55.5, 55.5, 54.5, 48, 45, 42.5, 37.5, 36.5)


@lru_cache(maxsize=1)
def backdrop() -> np.ndarray:
    rows = np.interp(np.arange(1920), ROWS, GREEN)[:, None]
    side = np.abs(np.arange(1080) - 540) / 540
    level = rows * (1 - 0.06 * side**2)
    page = level[..., None] * np.array([0.76, 1, 1.075])
    # Neighbouring greys would show as bands without some noise.
    return page + np.random.default_rng(0).uniform(-0.5, 0.5, page.shape)


@lru_cache(maxsize=1)
def paths() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance of the camera, then the farthest and nearest atom, per frame."""
    whole = np.arange(FRAMES)
    distance = blurred(np.interp(whole, AWAY, DISTANCE), 45)
    path, _ = sim.trajectory()
    near = np.array([view(path[f], f)[:, 2] for f in whole])
    return distance, blurred(near.min(1), 12), blurred(near.max(1), 12)


def blurred(values: np.ndarray, reach: int) -> np.ndarray:
    weight = np.hanning(2 * reach + 1)
    held = np.pad(values, reach, mode="reflect", reflect_type="odd")
    return np.convolve(held, weight / weight.sum(), mode="valid")


def view(points: np.ndarray, frame: float) -> np.ndarray:
    """Right, up and toward the camera, in nm."""
    turn = np.radians(70.6 - 0.038 * frame)
    x, up, z = np.moveaxis(np.asarray(points, float), -1, 0)
    right = x * np.cos(turn) - z * np.sin(turn)
    near = x * np.sin(turn) + z * np.cos(turn)
    return np.stack(
        [
            right,
            up * np.cos(DOWN) - near * np.sin(DOWN),
            near * np.cos(DOWN) + up * np.sin(DOWN),
        ],
        axis=-1,
    )


def seen(points: np.ndarray, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Page points, pixels in a nm and depth."""
    right, up, near = view(points, frame).T
    scale = LENS / (paths()[0][frame] - near)
    at = MIDDLE + np.stack([right, -up], axis=-1) * scale[:, None]
    return at, scale, near


def walls(frame: int) -> str:
    """The far corner of the box: its upright edge and the four that meet it."""
    half = sim.BOX / 2
    ends = [(-half, -half), (half, -half), (-half, half)]
    corners = np.array([(x, y, z) for y in (-half, half) for x, z in ends])
    at, *_ = seen(corners, frame)
    edges = [(0, 3), (0, 1), (0, 2), (3, 4), (3, 5)]
    return "".join(film.rule(*at[a], *at[b], "#FFFFFF0B", 3) for a, b in edges)


def tint(share: np.ndarray) -> np.ndarray:
    """Colours from the farthest atom, 0, to the nearest, 1."""
    stops = np.linspace(0, 1, len(OCHRE))
    return np.stack([np.interp(share, stops, OCHRE[:, k]) for k in range(3)], axis=-1)


def atoms(page: np.ndarray, frame: int) -> None:
    path, _ = sim.trajectory()
    at, scale, near = seen(path[frame], frame)
    _, far, front = (values[frame] for values in paths())
    share = np.clip((near - far) / (front - far), 0, 1) ** 1.15
    colours = tint(share)
    radius = np.interp(frame, SHRINK, RADIUS)
    for i in np.argsort(near):
        disc(page, at[i], scale[i] * radius, colours[i], share[i])


def disc(page, at, radius: float, colour: np.ndarray, share: float) -> None:
    """A flat disc, darker in its middle, with a halo when it is near."""
    halo = 0.16 * max(share - 0.6, 0) / 0.4
    reach = radius * (1.7 if halo else 1) + 2
    x0, y0 = np.maximum(np.floor(at - reach), 0).astype(int)
    x1, y1 = np.ceil(at + reach).astype(int)
    window = page[y0:y1, x0:x1]
    if not window.size:
        return
    rows, columns = np.mgrid[y0 : y0 + window.shape[0], x0 : x0 + window.shape[1]]
    away = np.hypot(columns + 0.5 - at[0], rows + 0.5 - at[1])
    inside = np.clip(radius - away + 0.5, 0, 1)[..., None]
    if halo:
        glow = halo * np.clip(1 - (away - radius) / (0.7 * radius), 0, 1) ** 2
        window += glow[..., None] * (1 - inside) * (colour - window)
    part = np.clip(away / radius, 0, 1)[..., None]
    lit = colour * (0.96 + 0.04 * np.clip(part / 0.7, 0, 1) ** 2)
    lit = lit + (2 + 8 * share) * part**3 * np.array([0.4, 1, 0.25])
    window += inside * (np.minimum(lit, 255) - window)


@lru_cache(maxsize=64)
def words(body: str) -> np.ndarray:
    return typeset.layer('#set text(font: "Inter")\n' + body)


def line(y: float, size: float, body: str, x: float, align: str) -> str:
    return typeset.line(y, size, INK, body, x, align)


def corners(frame: int) -> str:
    """What stands at the four corners: the substance, the clock and the method."""
    _, heat = sim.trajectory()
    time = f"{sim.clock(frame) / 1000:.2f}".replace(".", ",")
    near = heat[max(frame - 4, 0) : frame + 5]
    return (
        line(201, 54, "Argón", 70, "left")
        + line(188, 40, f"{time} nanosegundos", 1010, "right")
        + line(240, 40, f"{near.mean():.0f} kelvin", 1010, "right")
        + line(1585, 31.5, "100 átomos", 70, "left")
        + line(1629, 31.5, "Dinámica Molecular", 70, "left")
        + line(1585, 31.5, "LENNARD-JONES", 1010, "right")
    )


def painted(frame: int) -> np.ndarray:
    page = backdrop().copy()
    typeset.stamp(page, typeset.layer(walls(frame)))
    atoms(page, frame)
    typeset.stamp(page, words(corners(frame)), between(frame, 2, 14))
    for name, start, stop in STATES:
        opacity = between(frame, start, start + (SWAP if start else 13))
        opacity -= between(frame, stop, stop + SWAP) if stop else 0
        if opacity > 0:
            typeset.stamp(
                page,
                words(
                    "#set text(weight: 500)\n" + line(1544, 75.5, name, 540, "center")
                ),
                opacity,
            )
    return np.rint(np.clip(page, 0, 255)).astype(np.uint8)


def render(frames: Sequence[int]) -> list[np.ndarray]:
    return [painted(frame) for frame in frames]


def reel(frames: Sequence[int]) -> Iterator[np.ndarray]:
    # The workers inherit these instead of making them again.
    backdrop(), paths()
    return paint_all(render, frames)


if __name__ == "__main__":
    film.command("cluster", reel, __doc__, SECONDS)

"""Render the Hulse-Taylor pulsar reel: `python -m animations.pulsar [--out DIR]`."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from animations import palette, typeset
from animations import pulsar_sim as sim
from animations.palette import comma
from animations.pulsar_surface import Surface
from animations.typeset import line
from animations.video import FPS, encode

PERIOD = 3 * FPS  # frames in one orbit
ORBITS = 2  # the last frame leads into the first, so the reel loops
TITLE, TEXT = "#2B2375", "#2F2664"
PINK, CYAN = "#F51F8C", "#00A9C3"


def swatch(x: float, color: str) -> str:
    return (
        f"#place(top + left, dx: {x}pt, dy: 1384pt, "
        f'rect(width: 32pt, height: 21pt, fill: rgb("{color}")))\n'
    )


def source() -> str:
    soft = palette.SOFT
    parameters = (
        "PSR B1913+16:#h(.6em)"
        f'$m_1 = "{comma(sim.M1, 3)}" thin M_dot.o,#h(.45em) m_2 = "{comma(sim.M2, 3)}" thin M_dot.o,'
        f'#h(.45em) P = "{comma(sim.PERIOD_HOURS, 2)}" "h",#h(.45em) e = "{comma(sim.ECCENTRICITY, 3)}"$'
    )
    return "".join([
        line(84, 68.3, TITLE, "*Ondas gravitacionales*"),
        line(143, 44.4, TEXT, "púlsar binario de Hulse y Taylor"),
        line(
            211, 42.7, TEXT,
            "$display(h_+ = G / (c^4 r) (e_1^i e_1^j - e_2^i e_2^j)"
            " dot.double(Q)_(i j) (t - r / c))$",
        ),
        line(358, 42.4, TEXT, "$Q_(i j) = mu (x_i x_j - inline(1 / 3) delta_(i j) r^2)$"),
        line(440, 31.2, soft, parameters),
        line(783, 42, TEXT, "$y\\/lambda$", x=204),
        line(749, 32, TEXT, "1", x=298),
        line(694, 32, TEXT, "2", x=372),
        line(1173, 42, TEXT, "$x\\/lambda$", x=252),
        line(1219, 32, TEXT, "1", x=355),
        line(1266, 32, TEXT, "2", x=442),
        swatch(341, PINK),
        line(1395, 37.4, TEXT, "$r thin h_+ > 0$", x=455),
        swatch(618, CYAN),
        line(1395, 37.4, TEXT, "$r thin h_+ < 0$", x=733),
        line(1478, 32.3, soft, f'$lambda = c thin P = "{comma(sim.wavelength_au(), 1)}" "UA"$'),
    ])  # fmt: skip


def orbit() -> Iterator[np.ndarray]:
    """The frames of one period."""
    paper = typeset.draw(source())
    surface = Surface()
    for index in range(PERIOD):
        # Ink only darkens and the surface stays clear of the text.
        yield np.minimum(paper, surface.frame(index / PERIOD))
    surface.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out / "pulsar.mp4"
    encode(list(orbit()) * ORBITS, video)
    print(video)


if __name__ == "__main__":
    main()

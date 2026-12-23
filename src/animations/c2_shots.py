"""Frames of the C2 domain in two conditions, ray traced with PyMOL.

uv run --group proteins python -m animations.c2_shots [FIRST STOP]

Snapshots pile up over the present place of the domain; later a tube takes
their place, thicker where the RMSF is larger. Pictures already there are kept.
"""

import argparse
from pathlib import Path

import numpy as np

from animations import c2_data as data
from animations.raytrace import Stage, pdb, rgb

FRAMES = 540
SPAN = 500  # ns, one frame of the run each
SWAP = 360  # frame of the reel where the tube comes
FADE = 12  # frames that both are needed
EVERY = 25  # ns between snapshots
BOX = 90, 250, 990, 660  # part of the page: left, top, right, bottom
SCALE, SPOT = 8.69, (318, 447)
ASIDE = 428 / SCALE  # Å from one domain to the other
SWAY = np.radians(7), 270  # each way about the vertical, and frames of a turn
VIEW = np.array([[0.875, 0.174, 0.452], [-0.005, 0.937, -0.35], [-0.484, 0.304, 0.821]])
# Colours along the chain.
PALE = "#FFA44E", "#FB8E98", "#F268EC", "#BE76DE", "#7F78C4"
DEEP = "#EE8A2C", "#FF5046", "#F014BE", "#A80EDC", "#48309C"
OUTLINE = "#4A4346"


def when(frame: int) -> int:
    """The ns of the run shown in a frame of the reel."""
    return min(SPAN * frame // (FRAMES - 1), SPAN - 1)


def turned(frame: int) -> np.ndarray:
    angle = SWAY[0] * np.sin(2 * np.pi * frame / SWAY[1])
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]) @ VIEW


class Pair(Stage):
    """The domain in water at the left and with calcium and PIP2 at the right."""

    colors = PALE

    def __init__(self) -> None:
        super().__init__(BOX, SCALE, SPOT, OUTLINE)
        self.run, self.sides = data.domain(), range(len(data.SHOWN))
        self.dress()

    def dress(self) -> None:
        for name, value in {
            "ray_trace_mode": 0,
            "ray_shadows": 0,
            "ambient": 0.62,
            "specular": 0,
            "cartoon_loop_radius": 0.2,
            "cartoon_fancy_helices": 0,
        }.items():
            self.cmd.set(name, value)

    def at(self, side: int, time: int, view: np.ndarray) -> list:
        places = self.run.places[side, time] @ view.T + [side * ASIDE, 0, 0]
        return places.tolist()

    def add(self, name: str, side: int) -> None:
        run = self.run
        atoms = [
            (atom, "ALA", "A", number)
            for atom, number in zip(run.names, run.residues, strict=True)
        ]
        first = self.at(side, 0, VIEW)
        self.cmd.read_pdbstr(pdb(atoms, np.array(first)), name)
        self.cmd.dss(name)
        self.cmd.hide("everything", name)
        self.cmd.show("cartoon", name)
        self.paint(name, self.shades(side))

    def shades(self, side: int) -> np.ndarray:
        """The colour of each atom, by its place along the chain."""
        share = np.interp(self.run.residues, data.C2, (0, 1))
        stops = np.array([rgb(color) for color in self.colors])
        ends = np.linspace(0, 1, len(stops))
        return np.stack([np.interp(share, ends, stop) for stop in stops.T], -1)

    def times(self, frame: int) -> list[int]:
        """The snapshots up to now, and now."""
        return [*range(0, when(frame), EVERY), when(frame)]

    def draw(self, frame: int, path: Path) -> None:
        view = turned(frame)
        held = set(self.cmd.get_object_list() or [])
        for side in self.sides:
            for index, time in enumerate(self.times(frame)):
                name = f"s{side}_{index}"
                if name not in held:
                    self.add(name, side)
                self.cmd.load_coords(self.at(side, time, view), name)
        self.shoot(path)


CALM = 1.2, 3.6  # Å of RMSF, from grey to full colour
CALM_COLOR = "#4A4346"


class Tubes(Pair):
    """The same as tubes whose radius grows with the RMSF."""

    colors = DEEP

    def dress(self) -> None:
        for name, value in {
            "ray_shadows": 0,
            "ambient": 0.6,
            "specular": 0,
            "cartoon_putty_transform": 7,  # the RMSF itself, not scaled to its spread
            "cartoon_putty_radius": 0.21,
            "cartoon_putty_scale_min": -1,
            "cartoon_putty_scale_max": -1,
            "cartoon_putty_quality": 14,
            "cartoon_sampling": 10,
        }.items():
            self.cmd.set(name, value)

    def times(self, frame: int) -> list[int]:
        return [when(frame)]

    def swing(self, side: int) -> np.ndarray:
        return self.run.swing[data.SHOWN[side]].mean(0)

    def shades(self, side: int) -> np.ndarray:
        """Grey where the chain is calm."""
        swing = np.interp(self.run.residues, data.RESIDUES, self.swing(side))
        share = np.interp(swing, CALM, (0, 1))[:, None]
        return rgb(CALM_COLOR) + share * (super().shades(side) - rgb(CALM_COLOR))

    def add(self, name: str, side: int) -> None:
        super().add(name, side)
        wide = np.maximum(self.swing(side) - 0.6, 0.95)
        space = {"width": dict(zip(data.RESIDUES.tolist(), wide.tolist(), strict=True))}
        self.cmd.alter(name, "b = width[int(resi)]", space=space)
        self.cmd.cartoon("putty", name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="*")
    span = range(*(parser.parse_args().frames or [FRAMES]))
    for name, kind, shown in (
        ("snapshots", Pair, range(SWAP + FADE)),
        ("tubes", Tubes, range(SWAP, FRAMES)),
    ):
        folder = data.SHOTS / name
        folder.mkdir(parents=True, exist_ok=True)
        stage = None
        for frame in span:
            path = folder / f"{frame:04d}.png"
            if frame in shown and not path.exists():
                stage = stage or kind()
                stage.draw(frame, path)


if __name__ == "__main__":
    main()

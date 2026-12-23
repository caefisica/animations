"""Frames of phospholipase A2 along its first mode, ray traced with PyMOL.

uv run --group proteins python -m animations.modes_shots [FIRST STOP]

The chain passes smoothly through real snapshots in the order of q1.
Pictures already there are kept.
"""

import argparse
from pathlib import Path

import numpy as np

from animations import modes_data as data
from animations.c2_shots import DEEP
from animations.raytrace import Stage, pdb, rgb

FRAMES = 540
BOX = 72, 250, 1008, 1000  # part of the page: left, top, right, bottom
SCALE, SPOT = 6.8, (540, 1010)  # the origin is the middle of the membrane
TURN, TILT = np.radians(-50), np.radians(10)
OUTLINE, LOOP_COLOR = "#403A3A", "#1A1614"


def view() -> np.ndarray:
    """The page's axes: the membrane lies below, seen a little from above."""
    right = np.array([np.cos(TURN), np.sin(TURN), 0])
    down = np.array([0, 0, -1.0])
    up = np.cos(TILT) * down + np.sin(TILT) * np.cross(right, down)
    return np.array([right, up, np.cross(right, up)])


def between(keys: np.ndarray, frame: float) -> np.ndarray:
    """A Catmull-Rom curve through the snapshots."""
    at = frame / (FRAMES - 1) * (len(keys) - 1)
    index = min(int(at), len(keys) - 2)
    t = at - index
    before, start, stop, after = (
        keys[min(max(index + step, 0), len(keys) - 1)] for step in (-1, 0, 1, 2)
    )
    return start + t / 2 * (
        stop
        - before
        + t * (2 * before - 5 * start + 4 * stop - after)
        + t * t * (3 * (start - stop) + after - before)
    )


class Chain(Stage):
    def __init__(self) -> None:
        super().__init__(BOX, SCALE, SPOT, OUTLINE)
        self.saved = saved = data.saved()
        atoms = [
            (atom, "ALA", "A", number)
            for atom, number in zip(saved.names, saved.owners, strict=True)
        ]
        self.cmd.read_pdbstr(pdb(atoms, saved.keys[0] @ view().T), "fold")
        self.cmd.dss("fold")
        self.cmd.hide("everything")
        self.cmd.show("cartoon", "fold")
        self.cmd.set("cartoon_tube_radius", 1.0)
        self.cmd.cartoon("tube", f"resi {data.LOOP[0]}-{data.LOOP[1]}")
        self.paint("fold", self.shades())
        self.cmd.set("cartoon_loop_radius", 0.3)
        held = f"resi {data.LOOP[0]}-{data.LOOP[1]}"
        self.cmd.color("outline_", f"fold and not ss H+S and not ({held})")

    def shades(self) -> np.ndarray:
        owners = self.saved.owners
        share = (owners - owners[0]) / (owners[-1] - owners[0])
        stops = np.array([rgb(color) for color in DEEP])
        ends = np.linspace(0, 1, len(stops))
        colors = np.stack([np.interp(share, ends, stop) for stop in stops.T], -1)
        colors[(owners >= data.LOOP[0]) & (owners <= data.LOOP[1])] = rgb(LOOP_COLOR)
        return colors

    def draw(self, frame: int, path: Path) -> None:
        places = between(self.saved.keys, frame) @ view().T
        self.cmd.load_coords(places.tolist(), "fold")
        self.shoot(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="*")
    folder = data.SHOTS / "chain"
    folder.mkdir(parents=True, exist_ok=True)
    stage = None
    for frame in range(*(parser.parse_args().frames or [FRAMES])):
        path = folder / f"{frame:04d}.png"
        if not path.exists():
            stage = stage or Chain()
            stage.draw(frame, path)


if __name__ == "__main__":
    main()

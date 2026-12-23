"""Frames of cytosolic phospholipase A2, ray traced with PyMOL.

uv run --group proteins python -m animations.lipase_shots [FIRST STOP]

Each frame is three pictures: the protein under the membrane, its C2 domain,
and the site of the calcium. Pictures already there are kept.
"""

import argparse
from functools import lru_cache
from itertools import repeat
from pathlib import Path

import numpy as np

from animations import lipase_data as data
from animations.exon_data import fit
from animations.raytrace import Stage, pdb, rgb

# Rows that turn the run to the page: seen along y, the membrane above.
SIDE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
TURN = np.radians(52)  # of the site about the vertical, from there
ASIDE = np.array(
    [
        [np.cos(TURN), -np.sin(TURN), 0],
        [0, 0, 1],
        [-np.sin(TURN), -np.cos(TURN), 0],
    ]
)
# Pixels to an Å, and the point of the page where the origin falls.
WHOLE = 5.41, (543.5, 334)
DOMAIN = 9.22, (293, 1366.5)
SITE = 8.9, (777, 1359)
CALM = {"domain": 12, "site": 2}  # frames averaged to each side
HOLDS = 40, 41, 43, 65, 93, 95  # residues within 4 Å of the calcium at the start
DARK = "#16243A"
SKY, BLUE, GREEN, RED = "#8FBBEA", "#2464AC", "#1D8A6B", "#C8281E"
HAZE = "#A9C8F0"
# Colours from a buried atom to a bare one, and how crowded each of the two is.
SHADES = {
    "domain": ("#7FAEE4", "#B9D4F2", "#F1F7FE", 300, 80),
    "rest": ("#0E386F", "#3A78C2", "#8CBDF1", 330, 90),
    "lipids": ("#7E3D05", "#E0852F", "#FAD9B0", 330, 90),
    "marked": ("#06503A", "#1A9068", "#8FE2C3", 330, 90),
}


def shade(name: str, crowded: np.ndarray) -> np.ndarray:
    *colors, most, least = SHADES[name]
    share = (most - crowded) / (most - least)
    stops = np.array([rgb(color) for color in colors])
    return np.stack([np.interp(share, [0, 0.5, 1], stop) for stop in stops.T], -1)


class Whole(Stage):
    """The protein as balls under the membrane, paler where fewer atoms crowd."""

    def __init__(self) -> None:
        super().__init__(data.BOXES["whole"], *WHOLE, DARK)
        run = data.lipase()
        self.inside = run.residues <= data.C2[1]
        lipids = [("C", "LIP", "A", 1)] * len(run.lipids)
        self.cmd.read_pdbstr(pdb(lipids, run.lipids @ SIDE.T), "membrane")
        atoms = zip(run.names, run.kinds, repeat("A"), run.residues)
        self.cmd.read_pdbstr(pdb(atoms, run.shown[0] @ SIDE.T), "protein")
        self.cmd.hide("everything")
        self.cmd.show("spheres")
        self.paint(
            "membrane",
            np.where(
                run.marked[:, None],
                shade("marked", run.crowded),
                shade("lipids", run.crowded),
            ),
        )

    def draw(self, frame: int, path: Path) -> None:
        places = data.lipase().shown[frame].astype(float)
        self.cmd.load_coords((places @ SIDE.T).tolist(), "protein")
        bare = data.crowd(places)
        colors = np.where(
            self.inside[:, None], shade("domain", bare), shade("rest", bare)
        )
        self.paint("protein", colors)
        self.shoot(path)


@lru_cache(maxsize=2)
def held(width: int) -> np.ndarray:
    """The C2 domain through the run, held still on its first frame, in calm."""
    run = data.lipase()
    kept = (run.residues >= data.C2[0]) & (run.residues <= data.C2[1])
    places = run.shown[:, kept].astype(float)
    carbons = np.flatnonzero(run.names[kept] == "CA")
    places = np.array([fit(frame, places[0], carbons) for frame in places])
    return data.calm(places, width)


class Ribbon(Stage):
    """The C2 domain as a ribbon with the calcium."""

    kind, view, turn = "domain", DOMAIN, SIDE
    color, ball = SKY, 2.4

    def __init__(self) -> None:
        super().__init__(data.BOXES[self.kind], *self.view, DARK)
        run, cmd = data.lipase(), self.cmd
        kept = (run.residues >= data.C2[0]) & (run.residues <= data.C2[1])
        self.places = held(CALM[self.kind])
        carbons = run.names[kept] == "CA"
        self.middle = held(0)[0][carbons].mean(0)
        atoms = zip(run.names[kept], run.kinds[kept], repeat("A"), run.residues[kept])
        cmd.read_pdbstr(pdb(atoms, self.at(0)), "protein")
        ions = [("CA", "CAL", "A", 1), ("CA", "CAL", "A", 2)]
        cmd.read_pdbstr(pdb(ions, (run.calcium - self.middle) @ self.turn.T), "ions")
        for name, color in (
            ("ribbon_", self.color),
            ("red_", RED),
            ("green_", GREEN),
            ("haze_", HAZE),
        ):
            cmd.set_color(name, rgb(color).tolist())
        cmd.dss("protein")
        cmd.hide("everything")
        cmd.show("cartoon", "protein")
        cmd.color("ribbon_", "protein")
        cmd.show("spheres", "ions")
        cmd.color("red_", "ions")
        cmd.alter("ions", f"vdw = {self.ball}")
        cmd.set("cartoon_loop_radius", 0.2)
        cmd.set("cartoon_fancy_helices", 0)
        self.dress()

    def dress(self) -> None:
        self.cmd.set("cartoon_highlight_color", "grey70")

    def at(self, frame: int) -> np.ndarray:
        return (self.places[frame] - self.middle) @ self.turn.T

    def draw(self, frame: int, path: Path) -> None:
        self.cmd.load_coords(self.at(frame).tolist(), "protein")
        self.shoot(path)


class Site(Ribbon):
    """The same with its surface, and the residues that hold the calcium."""

    kind, view, turn = "site", SITE, ASIDE
    color, ball = BLUE, 2

    def dress(self) -> None:
        cmd = self.cmd
        chosen = "protein and resi " + "+".join(map(str, HOLDS))
        cmd.show("sticks", f"{chosen} and not name N+C+O")
        cmd.color("green_", f"{chosen} and not name N+C+O+CA")
        cmd.set("cartoon_color", "ribbon_", "protein")
        cmd.show("surface", "protein")
        cmd.set("surface_color", "haze_", "protein")
        cmd.set("transparency", 0.8)
        cmd.set("stick_radius", 0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="*")
    span = parser.parse_args().frames or [len(data.lipase().shown)]
    for name, kind in (("whole", Whole), ("domain", Ribbon), ("site", Site)):
        folder = data.SHOTS / name
        folder.mkdir(parents=True, exist_ok=True)
        stage = None
        for frame in range(*span):
            path = folder / f"{frame:04d}.png"
            if not path.exists():
                stage = stage or kind()
                stage.draw(frame, path)


if __name__ == "__main__":
    main()

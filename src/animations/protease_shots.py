"""Frames of the main protease, ray traced with PyMOL.

uv run --group proteins python -m animations.protease_shots [FIRST STOP]

Each frame is two pictures: the whole dimer, and the site of the inhibitor.
Pictures already there are kept.
"""

import argparse
from pathlib import Path

import numpy as np

from animations import protease_data as data
from animations.raytrace import Stage, pdb, rgb

CATALYTIC = 41, 145
SKIN = 14  # Å from the inhibitor that the surface covers
SLAB = 25, 23.3  # Å before and behind the inhibitor that the site shows

# Part of the page, pixels to an Å, the rows that turn
# the run to the page, a point of the run and where it lies on the page.
WHOLE = (
    data.BOXES["whole"],
    9.836,
    ((0.0633, 0.0797, -0.9948), (-0.1949, 0.9786, 0.066), (0.9788, 0.1897, 0.0775)),
    None,
    (544.1, 525.3),
)
SITE = (
    data.BOXES["site"],
    13.052,
    ((0.1424, 0.703, -0.6968), (-0.421, 0.6802, 0.6001), (0.8958, 0.2079, 0.3928)),
    "X",
    (284.6, 1359.7),
)
DARK = "#16243A"
COLORS = {
    "blue_": "#2464AC",
    "green_": "#1D8A6B",
    "orange_": "#EE8A32",
    "haze_": "#3C82D8",  # surface
    "glow_": "#5CF08A",  # surface by the catalytic pair
}
# Colour of a buried atom and of a bare one, and how crowded each is.
SHADES = {
    "A": ("#1C5CA8", "#8FC0EE", 105, 20),
    "B": ("#7DAEDF", "#E6F3FE", 105, 20),
    "X": ("#DC7420", "#FDD9AC", 95, 30),
}


class Scene(Stage):
    """One of the two pictures, of a run turned to the page."""

    def __init__(self, view: tuple) -> None:
        box, scale, turn, about, spot = view
        super().__init__(box, scale, spot, DARK)
        self.run = run = data.protease()
        self.turn = np.array(turn)
        # The view was measured on the frame at 8.4 ns.
        still = run.shown[21]
        chosen = run.chains == about if about else np.isin(run.chains, ["A", "B"])
        self.middle = still[chosen].mean(0)
        atoms = zip(run.names, run.kinds, run.chains, run.residues, strict=True)
        self.cmd.read_pdbstr(pdb(atoms, self.at(0)), "all_atoms")
        self.cmd.hide("everything")
        for name, color in COLORS.items():
            self.cmd.set_color(name, rgb(color).tolist())

    def at(self, frame: int) -> np.ndarray:
        return (self.run.shown[frame] - self.middle) @ self.turn.T


class Whole(Scene):
    """Both protomers as balls, paler where fewer atoms crowd around."""

    def __init__(self) -> None:
        super().__init__(WHOLE)
        self.cmd.show("spheres")

    def draw(self, frame: int, path: Path) -> None:
        places = self.at(frame)
        self.cmd.load_coords(places.tolist(), "all_atoms")
        bare = data.crowd(self.run.shown[frame].astype(float))
        chains = np.where(self.run.chains == "Y", "X", self.run.chains)
        shade = np.zeros((len(bare), 3))
        for chain, (deep, pale, most, least) in SHADES.items():
            share = np.clip((most - bare) / (most - least), 0, 1)[:, None]
            mixed = rgb(deep) + share * (rgb(pale) - rgb(deep))
            shade = np.where((chains == chain)[:, None], mixed, shade)
        self.paint("all_atoms", shade)
        self.shoot(path)


class Site(Scene):
    """Protomer A as a ribbon, with the inhibitor and the residues it touches."""

    def __init__(self) -> None:
        super().__init__(SITE)
        cmd = self.cmd
        cmd.remove("chain B+Y")
        cmd.dss("chain A")
        cmd.show("cartoon", "chain A")
        cmd.color("blue_", "chain A")
        cmd.select("near_", "byres (chain A within 4 of chain X)")
        cmd.show("sticks", "near_ and not name N+C+O")
        pair = "chain A and resi " + "+".join(map(str, CATALYTIC))
        cmd.show("sticks", f"{pair} and not name N+C+O")
        cmd.color("green_", pair)
        cmd.show("sticks", "chain X")
        cmd.color("orange_", "chain X")
        near = f"byres (chain A within {SKIN} of chain X)"
        self.mine = np.isin(self.run.chains, ["A", "X"])
        chosen = set()
        cmd.iterate(near, "chosen.add(index - 1)", space={"chosen": chosen})
        self.skin = np.flatnonzero(self.mine)[sorted(chosen)]
        cmd.create("skin", near)
        cmd.hide("everything", "skin")
        cmd.show("surface", "skin")
        cmd.set("surface_color", "haze_", "skin")
        cmd.set("surface_color", "glow_", f"skin and {pair}")
        for name, value in {
            "transparency": 0.7,
            "stick_radius": 0.2,
            "cartoon_loop_radius": 0.22,
            "cartoon_fancy_helices": 0,
            "ray_interior_color": "blue_",
        }.items():
            cmd.set(name, value)

    def draw(self, frame: int, path: Path) -> None:
        places = self.at(frame)
        self.cmd.load_coords(places[self.mine].tolist(), "all_atoms")
        self.cmd.load_coords(places[self.skin].tolist(), "skin")
        self.shoot(path, *SLAB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="*")
    span = parser.parse_args().frames or [len(data.protease().shown)]
    for name, kind in (("whole", Whole), ("site", Site)):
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

"""Frames of the Trp-cage at 300 K and at 500 K, ray traced with PyMOL.

uv run --group proteins python -m animations.trpcage_shots [FIRST STOP]

Both proteins are on every picture. Pictures already there are kept.
"""

import argparse
from pathlib import Path

import numpy as np

from animations import trpcage_data as data
from animations.raytrace import Stage, pdb, rgb

SPOT, ASIDE = (278, 540), 540  # middle of the first protein, and px to the second
CALM = 8  # saved frames of the Gaussian that smooths the path
FOLLOW = 0.01  # how fast the pose that the hot run is laid on forgets
HOLD, BLEND = 40, 16  # saved frames that settle the fold, and its colour
OUTLINE = "#33291F"
LIT = "#C92F17"  # the red of the helix, which the shade darkens
INDOL, CAGE, BRIDGE = "#1C6B45", "#57297D", "#8C7429"
STICKS = {
    6: INDOL,
    3: CAGE,
    12: CAGE,
    17: CAGE,
    18: CAGE,
    19: CAGE,
    9: BRIDGE,
    16: BRIDGE,
}
RINGS = {
    6: ("CG", "CD1", "NE1", "CE2", "CD2", "CE3", "CZ2", "CZ3", "CH2"),
    3: ("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
}
SHAPES = np.array(["H", "H", "S", "L", "L", "L"])  # of the cartoon, for each kind
NEAR = 4.0  # Å between the charges of the salt bridge when it is drawn
# Where the alpha carbons of the native fold go on the page, in px.
SKETCH = np.array(
    [
        (119, 565),
        (157, 543),
        (189, 540),
        (190, 600),
        (230, 590),
        (245, 545),
        (250, 640),
        (270, 635),
        (296, 660),
        (330, 635),
        (337, 584),
        (321, 550),
        (365, 543),
        (400, 597),
        (428, 559),
        (409, 528),
        (365, 502),
        (308, 458),
        (258, 465),
        (208, 421),
    ],
    float,
)


def view(native: np.ndarray) -> tuple[np.ndarray, float]:
    """The turn that lays the native fold on the sketch, and px to an Å."""
    flat = (SKETCH - SKETCH.mean(0)) * [1, -1]
    rows = np.linalg.lstsq(native - native.mean(0), flat, rcond=None)[0].T
    left, sizes, right = np.linalg.svd(rows, full_matrices=False)
    across, up = left @ right
    return np.stack([across, up, np.cross(across, up)]), sizes.mean()


def laid(run: data.Run, follow: float) -> np.ndarray:
    """The path without its drift, each frame turned onto a pose that follows it."""
    chain = run.names == "CA"
    pose = data.centred(run.native[chain])
    path = run.places - run.places[:, chain].mean(1, keepdims=True)
    for places in path:
        places[:] = places @ data.turns(places[chain], pose)
        pose += follow * (places[chain] - pose)
    return path


def weights(at: int, reach: int, last: int) -> tuple[np.ndarray, np.ndarray]:
    """Saved frames about one, and a Gaussian over them."""
    lags = np.arange(-3 * reach, 3 * reach + 1)
    share = np.exp(-0.5 * (lags / reach) ** 2)
    return np.clip(at + lags, 0, last), share / share.sum()


class Protein:
    """One run, smooth in time and turned to the eye."""

    def __init__(self, run: data.Run, follow: float) -> None:
        self.run, self.path = run, laid(run, follow)
        self.turn, self.scale = view(run.native[run.names == "CA"])
        self.solid = np.char.find(run.names, "H") != 0
        self.rings = [
            [run.atom(name, residue) for name in names]
            for residue, names in RINGS.items()
        ]

    def places(self, at: int) -> np.ndarray:
        near, share = weights(at, CALM, len(self.path) - 1)
        smooth = np.tensordot(share, self.path[near], 1)
        for ring in self.rings:  # a mean of turned rings is no ring
            flat = data.centred(self.path[at, ring])
            middle = smooth[ring].mean(0)
            smooth[ring] = flat @ data.turns(flat, smooth[ring] - middle) + middle
        return smooth[self.solid] @ self.turn.T

    def shapes(self, at: int) -> np.ndarray:
        """The letter of each residue for the cartoon."""
        near, share = weights(at, HOLD, len(self.path) - 1)
        votes = np.stack([share @ (self.run.kinds[near] == k) for k in range(6)])
        return SHAPES[votes.argmax(0)]

    def shades(self, at: int) -> np.ndarray:
        """The colour of each atom."""
        near, share = weights(at, BLEND, len(self.path) - 1)
        colors = np.array([rgb(color) for color in (LIT, *data.COLORS[1:])])
        shades = np.tensordot(share, colors[self.run.kinds[near]], 1)
        return shades[self.run.residues[self.solid] - 1]


class Pair(Stage):
    def __init__(self) -> None:
        runs = data.runs()
        self.proteins = {
            name: Protein(run, follow)
            for (name, run), follow in zip(runs.items(), (0, FOLLOW), strict=True)
        }
        self.pace = self.proteins["cold"].scale
        super().__init__(data.BOX, self.pace, SPOT, OUTLINE)
        for name, value in {
            "cartoon_fancy_helices": 0,
            "cartoon_loop_radius": 0.55,
            "cartoon_oval_length": 1.35,
            "cartoon_oval_width": 0.32,
            "cartoon_rect_length": 1.5,
            "cartoon_rect_width": 0.4,
            "cartoon_sampling": 12,
            "stick_radius": 0.13,
            "dash_radius": 0.08,
            "dash_gap": 0.35,
            "dash_length": 0.25,
            "dash_round_ends": 1,
        }.items():
            self.cmd.set(name, value)
        for name, color in (("indol_", INDOL), ("cage_", CAGE), ("bridge_", BRIDGE)):
            self.cmd.set_color(name, rgb(color).tolist())

    def add(self, name: str, places: np.ndarray) -> None:
        run, solid = self.proteins[name].run, self.proteins[name].solid
        called = {"OC1": "O", "OC2": "OXT"}
        atoms = [
            (called.get(atom, atom), "ALA", "A", number)
            for atom, number in zip(run.names[solid], run.residues[solid], strict=True)
        ]
        self.cmd.read_pdbstr(pdb(atoms, places), name)
        self.cmd.hide("everything", name)
        self.cmd.show("cartoon", name)
        colors = {INDOL: "indol_", CAGE: "cage_", BRIDGE: "bridge_"}
        for residue, color in STICKS.items():
            side = f"{name} and resi {residue} and not name C+O"
            side += "" if residue in (12, 17, 18, 19) else " and not name N"
            self.cmd.show("sticks", side)
            self.cmd.set_bond("stick_color", colors[color], side)

    def bridge(self, name: str) -> None:
        """Dots between the charges of Asp9 and Arg16 when they are close."""
        ends = (
            f"{name} and resi 9 and name OD1+OD2",
            f"{name} and resi 16 and name NE+NH1+NH2",
        )
        first, second = (self.cmd.get_coords(end) for end in ends)
        gaps = np.linalg.norm(first[:, None] - second[None], axis=-1)
        self.cmd.delete(f"dots_{name}")
        if gaps.min() > NEAR:
            return
        one, two = np.unravel_index(gaps.argmin(), gaps.shape)
        for end, spot in (("a", first[one]), ("b", second[two])):
            self.cmd.delete(f"end_{end}")
            self.cmd.pseudoatom(f"end_{end}", pos=spot.tolist())
            self.cmd.hide("everything", f"end_{end}")
        self.cmd.distance(f"dots_{name}", "end_a", "end_b")
        self.cmd.hide("labels", f"dots_{name}")
        self.cmd.set("dash_color", "bridge_", f"dots_{name}")

    def draw(self, frame: int, path: Path) -> None:
        at = data.moment(frame)
        held = self.cmd.get_object_list() or []
        for side, (name, protein) in enumerate(self.proteins.items()):
            places = protein.places(at) + [side * ASIDE / self.pace, 0, 0]
            if name not in held:
                self.add(name, places)
            self.cmd.load_coords(places.tolist(), name)
            space = {"shapes": protein.shapes(at).tolist(), "int": int}
            self.cmd.alter(name, "ss = shapes[int(resi) - 1]", space=space)
            self.paint(name, protein.shades(at))
            self.cmd.rebuild(name)
            self.bridge(name)
        self.shoot(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="*")
    parser.add_argument("--only", type=int, nargs="*")
    args = parser.parse_args()
    data.SHOTS.mkdir(parents=True, exist_ok=True)
    stage = Pair()
    for frame in args.only or range(*(args.frames or [data.FRAMES])):
        path = data.SHOTS / f"{frame:04d}.png"
        if not path.exists():
            stage.draw(frame, path)


if __name__ == "__main__":
    main()

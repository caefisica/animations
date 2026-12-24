"""A duplex drawn as two tubes with flat rings, or as balls and sticks."""

from functools import cache

import numpy as np
import pyvista as pv

from animations.duplex_data import PAIRS, RING, Duplex, facing

RNA, DNA, PLAIN = "#C94F17", "#1F6FB2", "#9A938B"
GOLD, GREEN, VIOLET, LIME = "#D9A21B", "#2F9E63", "#8E44AD", "#6FBF73"
ELEMENTS = {"N": "#2146B8", "O": "#B01E1E", "P": "#E0A21A", "H": "#DCD8D2"}
SIX = ("N1", "C2", "N3", "C4", "C5", "C6")
FIVE = ("C4", "C5", "N7", "C8", "N9")
TUBE, EDGE, BALL = 1.08, 0.17, 0.72  # Å
FINE = 8  # points of the tube for each phosphate
GROOVE = slice(4)  # the pairs of phosphates that light up
DEPTH = 400.0  # Å from the eye to the axis

# The pose of the first frame: rows are right, up and towards the eye.
POSE = np.array(
    [
        [-0.2583, -0.3712, -0.8919],
        [-0.3924, -0.8033, 0.4480],
        [-0.8827, 0.4658, 0.0618],
    ]
)
SPIN = 0.0975  # degrees a frame about the page's horizontal


def pose(frame: float) -> np.ndarray:
    turn = np.radians(SPIN * frame)
    cos, sin = np.cos(turn), np.sin(turn)
    return np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]]) @ POSE


def spline(points: np.ndarray, fine: int = FINE) -> np.ndarray:
    """A smooth line through every point (Catmull-Rom)."""
    ends = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    a, b, c, d = (ends[k : len(ends) - 3 + k, None] for k in range(4))
    t = np.linspace(0, 1, fine, endpoint=False)[None, :, None]
    line = (
        b
        + t
        * ((c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a)))
        / 2
    )
    return np.vstack([line.reshape(-1, 3), points[-1]])


def mixed(one: str, other: str, share: float) -> str:
    """A colour between two."""
    ends = [[int(tone[k : k + 2], 16) for k in (1, 3, 5)] for tone in (one, other)]
    return "#" + "".join(
        f"{round(a + share * (b - a)):02X}" for a, b in zip(*ends, strict=True)
    )


@cache
def rings(
    names: tuple[str, ...], steps: tuple[int, ...]
) -> list[tuple[int, list[int]]]:
    """Every flat ring as its nucleotide and the places of its atoms."""
    at = {
        (step, name): i for i, (step, name) in enumerate(zip(steps, names, strict=True))
    }
    found = []
    for step in sorted(set(steps)):
        for ring in (RING, SIX, FIVE):
            if all((step, name) in at for name in ring):
                found.append((step, [at[step, name] for name in ring]))
    return found


@cache
def links(names: tuple[str, ...], steps: tuple[int, ...], strand: int) -> np.ndarray:
    """Pairs of atoms whose bonds hold the bases and sugars to the backbone."""
    at = {
        (step, name): i for i, (step, name) in enumerate(zip(steps, names, strict=True))
    }
    found = []
    for step in range(strand * PAIRS, (strand + 1) * PAIRS):
        base = "N9" if (step, "N9") in at else "N1"
        for one, other in (("C1'", base), ("C4'", "C5'"), ("C5'", "O5'")):
            found.append((at[step, one], at[step, other]))
    return np.array(found)


class View:
    """An offscreen scene seen from far, in page pixels."""

    def __init__(self, size: tuple[int, int], paper: str) -> None:
        self.size = size
        self.plotter = pv.Plotter(
            off_screen=True, window_size=size, lighting="light kit"
        )
        self.plotter.set_background(paper)
        self.plotter.enable_anti_aliasing("ssaa")

    def clear(self) -> None:
        self.plotter.clear_actors()

    def solid(self, mesh: pv.PolyData, color: str, smooth: bool = True) -> None:
        self.plotter.add_mesh(
            mesh, color=color, smooth_shading=smooth, ambient=0.32, diffuse=0.75,
            specular=0.18, specular_power=25, reset_camera=False, render=False,
        )  # fmt: skip

    def balls(self, places: np.ndarray, radius: float, color: str) -> None:
        if len(places):
            ball = pv.Sphere(radius=radius, theta_resolution=24, phi_resolution=24)
            self.solid(
                pv.PolyData(np.asarray(places, float)).glyph(
                    geom=ball, scale=False, orient=False
                ),
                color,
            )

    def sticks(
        self, starts: np.ndarray, stops: np.ndarray, radius: float, color: str
    ) -> None:
        if len(starts):
            points = np.stack([starts, stops], 1).reshape(-1, 3).astype(float)
            pairs = np.arange(len(points)).reshape(-1, 2)
            lines = np.c_[np.full(len(pairs), 2), pairs].ravel()
            self.solid(
                pv.PolyData(points, lines=lines).tube(radius=radius, n_sides=12), color
            )

    def rope(self, line: np.ndarray, color: str, radius: float = TUBE) -> None:
        """A tube with round ends."""
        self.solid(pv.MultipleLines(line).tube(radius=radius, n_sides=24), color)
        self.balls(line[[0, -1]], radius, color)

    def cartoon(
        self,
        duplex: Duplex,
        places: np.ndarray,
        colors: tuple[str, str],
        flat_colors: tuple[str, str] | None = None,
    ) -> None:
        name, step = duplex.name, duplex.step
        for strand, color in enumerate(colors):
            mine = step // PAIRS == strand
            beads = places[mine & (name == "P")]
            first = places[mine & (name == "O5'")][:1]
            self.rope(spline(np.vstack([first, beads])), color)
            flat = [
                ring
                for at, ring in rings(tuple(name), tuple(step))
                if at // PAIRS == strand
            ]

            corners = [places[ring] for ring in flat]
            faces = []
            count = 0
            for corner in corners:
                faces += [len(corner), *range(count, count + len(corner))]
                count += len(corner)
            if flat_colors:
                color = flat_colors[strand]
            self.solid(
                pv.PolyData(np.vstack(corners), faces=faces), color, smooth=False
            )

            joined = links(tuple(name), tuple(step), strand)
            starts = np.vstack([*corners, places[joined[:, 0]]])
            stops = np.vstack(
                [*(np.roll(c, -1, 0) for c in corners), places[joined[:, 1]]]
            )
            self.sticks(starts, stops, EDGE, color)
        if not flat_colors:
            self.balls(places[name == "O2'"], BALL, GREEN)

    def groove(self, duplex: Duplex, places: np.ndarray, colors, seen: float) -> None:
        """Light the phosphates that face each other over the minor groove."""
        beads = places[duplex.name == "P"]
        for side, color in enumerate(colors):
            mine = sorted(pair[side] for pair in facing()[GROOVE])
            strand = beads[side * (PAIRS - 1) : (side + 1) * (PAIRS - 1)]
            whole = spline(strand)
            run = whole[mine[0] * FINE : mine[-1] * FINE + 1]
            tone = mixed(color, GOLD, seen)
            self.solid(pv.MultipleLines(run).tube(radius=1.03 * TUBE, n_sides=24), tone)
            self.balls(strand[mine], (1 + 0.45 * seen) * TUBE, tone)

    def pair(self, duplex: Duplex, places: np.ndarray, index: int, colors) -> None:
        """One pair of bases as balls and sticks, centred, coloured by element."""
        steps = index, 2 * PAIRS - 1 - index
        mine = np.isin(duplex.step, steps)
        spots, names = places[mine], duplex.name[mine]
        strand = duplex.step[mine] // PAIRS
        spots = spots - spots.mean(0)

        light = np.array([name.lstrip("0123456789")[0] == "H" for name in names])
        gap = np.linalg.norm(spots[:, None] - spots[None], axis=-1)
        apart = strand[:, None] != strand[None]
        limit = np.where(light[:, None] | light[None], 1.25, 1.85)
        one, other = np.nonzero(
            np.triu((gap < limit) & ~apart & ~(light[:, None] & light), 1)
        )
        # A methyl that spins averages to a point on its axis: leave it out.
        spun = light[one] | light[other]
        held = ~spun | (gap[one, other] > 0.8)
        one, other = one[held], other[held]
        shown = np.unique(np.r_[one, other])

        paint = [
            GREEN
            if name == "O2'"
            else ELEMENTS.get(name.lstrip("0123456789")[0], colors[side])
            for name, side in zip(names, strand, strict=True)
        ]
        halves = (spots[one] + spots[other]) / 2
        for color in dict.fromkeys(paint):
            own = np.array([tone == color for tone in paint])
            size = 0.36 if color == ELEMENTS["H"] else 0.62 if color == GREEN else 0.5
            self.balls(spots[shown[own[shown]]], size, color)
            starts = np.vstack([spots[one[own[one]]], spots[other[own[other]]]])
            stops = np.vstack([halves[own[one]], halves[own[other]]])
            self.sticks(starts, stops, 0.2, color)

        polar = np.array(
            [name[0] in "NO" and "'" not in name and "P" not in name for name in names]
        )
        near = np.triu((gap < 3.3) & apart & polar[:, None] & polar, 1)
        one, other = np.nonzero(near)
        self.sticks(spots[one], spots[other], 0.08, ELEMENTS["H"])

    def frame(
        self, turn: np.ndarray, scale: float, at: tuple[float, float]
    ) -> np.ndarray:
        """The scene with `scale` pixels to the Å and its origin `at` a pixel."""
        width, height = self.size
        middle = np.array(
            [(width / 2 - at[0]) / scale, (at[1] - height / 2) / scale, 0]
        )
        focus = middle @ turn
        camera = self.plotter.camera
        camera.focal_point = focus
        camera.position = focus + DEPTH * turn[2]
        camera.up = turn[1]
        camera.view_angle = np.degrees(2 * np.arctan(height / 2 / scale / DEPTH))
        camera.clipping_range = (DEPTH - 150, DEPTH + 150)
        self.plotter.render()
        return np.asarray(self.plotter.screenshot(return_img=True))[..., :3]

    def close(self) -> None:
        self.plotter.close()

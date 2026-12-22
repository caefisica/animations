"""Surfaces of equal vorticity in the vortex, one file for each film frame.

python -m animations.cascade_surfaces [--data DIR]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyvista

# Early on, a share of the largest vorticity. Later the largest one is a thin
# spot, and the level is a multiple of the rms vorticity, set at these film
# frames. The multiple peaks while the first sheets tear.
SHARE = 0.8
MULTIPLES = {
    90: 2.16, 95: 2.2, 112: 2.2, 126: 2.75, 130: 2.98, 134: 3.2, 138: 3.45,
    142: 4.35, 148: 3.9, 152: 3.6, 155: 3.35, 160: 2.95, 170: 2.5, 180: 2.25,
}  # fmt: skip


def whole(octant: np.ndarray) -> np.ndarray:
    """The full box from its first octant, which the walls at half length mirror."""
    for axis in range(3):
        back = np.flip(octant, axis).take(range(1, octant.shape[axis]), axis)
        octant = np.concatenate([octant, back], axis)
    return octant


def surface(field: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Points in units of the box, about its centre, and triangles."""
    grid = pyvista.ImageData(
        dimensions=field.shape,
        spacing=[1 / (side - 1) for side in field.shape],
        origin=(-0.5, -0.5, -0.5),
    )
    grid["field"] = field.ravel(order="F")
    skin = grid.contour([level], "field", method="flying_edges")
    return skin.points.astype(np.float32), skin.regular_faces.astype(np.int32)


def level(frame: int, spin: np.ndarray) -> float:
    if frame < min(MULTIPLES):
        return SHARE * float(spin.max())
    multiple = np.interp(frame, list(MULTIPLES), list(MULTIPLES.values()))
    return float(multiple * np.sqrt((spin**2).mean()))


def cut(source: Path) -> None:
    spin = whole(np.load(source).astype(np.float32))
    frame = int(source.stem.removeprefix("spin-"))
    points, faces = surface(spin, level(frame, spin))
    np.savez(source.with_suffix(".npz"), points=points, faces=faces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("media/cascade"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(cut, sorted(args.data.glob("spin-*.npy"))))


if __name__ == "__main__":
    main()

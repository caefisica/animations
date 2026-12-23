"""The surface of the SARS-CoV-2 spike and the electric potential just off it.

uv run python -m animations.spike_data FOLDER

FOLDER is the unpacked spike archive of the Amaro Lab
(https://amarolab.ucsd.edu/data.php): for each variant, the atoms with their
charges (.pqr) and the potential that APBS found on a grid (.dx), in kT/e.
Kim, Kearns, Rosenfeld et al., GlycoGrip, ACS Cent. Sci. 2022.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

STORE = Path("media/spike/spike.npz")
VARIANTS = "wt", "alpha", "beta", "delta"
WATER = 1.4  # radius of the probe, Å; the potential is read this far out
CELL = 0.8  # Å between points of the grid that the surface comes from
SHOTS = Path("media/spike")
LIMIT = 3  # potential of the strongest colours of the pictures, kT/e
COLORS = "#CC3A30", "#F1F0EF", "#2E5CC8"
FAULT = 12.0  # kT/e
BLUR = 2.0  # Å over which the skin rounds each atom
BARE = 1.4  # hydrogens have a smaller radius, and the skin leaves them out


@dataclass(frozen=True)
class Spike:
    points: np.ndarray  # corners of the surface, Å, about the middle of the spike
    faces: np.ndarray  # corners of each triangle
    volts: np.ndarray  # potential off each corner, kT/e
    charge: float  # e
    atoms: int


@dataclass(frozen=True)
class Field:
    values: np.ndarray
    origin: np.ndarray
    steps: np.ndarray

    def at(self, points: np.ndarray) -> np.ndarray:
        """Values between the points of the grid, linear along each axis."""
        place = (points - self.origin) / self.steps
        low = np.clip(place.astype(int), 0, np.array(self.values.shape) - 2)
        rest = place - low
        total = np.zeros(len(points))
        for corner in np.ndindex(2, 2, 2):
            share = np.prod(np.where(corner, rest, 1 - rest), axis=1)
            total += share * self.values[tuple((low + corner).T)]
        return total


def atoms(path: Path) -> np.ndarray:
    """Place, charge and radius of every atom of a .pqr file."""
    lines = path.read_text().splitlines()
    rows = [line.split()[-5:] for line in lines if line.startswith(("ATOM", "HETATM"))]
    return np.array(rows, dtype=float)


def potential(path: Path, block: int = 1 << 26) -> Field:
    """The grid of an OpenDX file."""
    with path.open("rb") as file:
        steps = []
        for line in file:
            words = line.split()
            if words[0] == b"origin":
                origin = np.array(words[1:], dtype=float)
            elif words[0] == b"delta":
                steps.append(max(map(float, words[1:])))
            elif b"gridpositions" in words:
                shape = tuple(map(int, words[-3:]))
            elif b"follows" in words:
                break
        values = np.empty(np.prod(shape), dtype=np.float32)
        filled, tail = 0, b""
        while filled < len(values):
            chunk = file.read(block)
            if not chunk:
                raise ValueError(f"{path} ends early")
            text, _, tail = (tail + chunk).rpartition(b"\n")
            words = text.partition(b"attribute")[0].split()
            values[filled : filled + len(words)] = np.array(words, dtype=np.float32)
            filled += len(words)
    return Field(values.reshape(shape), origin, np.array(steps))


@njit(cache=True)
def cloud(shape, origin, cell, places, radii):
    """Sum over the atoms of a bell that is 1 at the radius of each."""
    field = np.zeros(shape, dtype=np.float32)
    low, high = np.empty(3, dtype=np.int64), np.empty(3, dtype=np.int64)
    for n in range(len(places)):
        reach = (radii[n] + 3 * BLUR) / cell
        for axis in range(3):
            at = (places[n, axis] - origin[axis]) / cell
            low[axis] = max(0, int(np.ceil(at - reach)))
            high[axis] = min(shape[axis], int(np.floor(at + reach)) + 1)
        for i in range(low[0], high[0]):
            x = (origin[0] + i * cell - places[n, 0]) ** 2
            for j in range(low[1], high[1]):
                y = x + (origin[1] + j * cell - places[n, 1]) ** 2
                for k in range(low[2], high[2]):
                    z = y + (origin[2] + k * cell - places[n, 2]) ** 2
                    field[i, j, k] += np.exp((radii[n] ** 2 - z) / (2 * BLUR**2))
    return field


def surface(places: np.ndarray, radii: np.ndarray):
    """A smooth skin around the atoms, as a mesh."""
    import pyvista as pv

    low = places.min(0) - 10
    shape = tuple(int(n) for n in np.ceil((places.max(0) + 10 - low) / CELL) + 1)
    grid = pv.ImageData(dimensions=shape, spacing=(CELL,) * 3, origin=low)
    grid["cloud"] = cloud(shape, low, CELL, places, radii).ravel(order="F")
    mesh = grid.contour([1], scalars="cloud", method="flying_edges")
    mesh = mesh.connectivity("largest").extract_surface(algorithm="dataset_surface")
    return mesh.compute_normals(auto_orient_normals=True, split_vertices=False)


def mended(volts: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The potential, with a faulty spot given the value around it.

    The grid of the original holds hundreds of kT/e, of both signs, at a spot
    with no atom. Everywhere else the potential stays under 12 kT/e.
    """
    volts = volts.copy()
    wrong = np.abs(volts) > FAULT
    while wrong.any():
        gap = np.linalg.norm(points - points[np.argmax(wrong)], axis=1)
        around = (gap > 6) & (gap < 8) & ~wrong
        volts[gap <= 6] = np.median(volts[around])
        wrong[gap <= 6] = False
    return volts


def gather(folder: Path) -> Spike:
    """One variant."""
    (listed,), (grid,) = folder.glob("*.pqr"), folder.glob("*.dx")
    table = atoms(listed)
    heavy = table[table[:, 4] > BARE]
    mesh = surface(heavy[:, :3], heavy[:, 4])
    points = np.asarray(mesh.points, dtype=float)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    volts = potential(grid).at(points + WATER * np.asarray(mesh.point_normals))
    middle = (table[:, :3].min(0) + table[:, :3].max(0)) / 2
    return Spike(
        (points - middle).astype(np.float32),
        faces.astype(np.int32),
        mended(volts, points).astype(np.float32),
        float(table[:, 3].sum()),
        len(table),
    )


@lru_cache(maxsize=1)
def spikes() -> dict[str, Spike]:
    if not STORE.exists():
        raise SystemExit("Run animations.spike_data first")
    with np.load(STORE) as data:
        fields = Spike.__dataclass_fields__
        return {
            name: Spike(*(data[f"{name}_{field}"][()] for field in fields))
            for name in VARIANTS
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    store = {}
    for name in VARIANTS:
        spike = gather(folder / f"{name}_closed")
        store |= {f"{name}_{field}": value for field, value in vars(spike).items()}
        print(
            f"{name}: {spike.atoms} atoms, {spike.charge:.2f} e, "
            f"{len(spike.points)} corners, median {np.median(spike.volts):.2f} kT/e",
            flush=True,
        )
    STORE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE, **store)


if __name__ == "__main__":
    main()

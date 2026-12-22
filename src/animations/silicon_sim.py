"""Valence charge of silicon and the geometry of its cubic cell.

The cube has side 1 and an atom at its origin. Densities are relative to the mean.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.bands_sim import (
    PRIMITIVE,
    SILICON,
    cell_mesh,
    fold,
    hamiltonian,
    path,
    plane_waves,
)

GRID = 96  # points along each side of the cube
COARSE = 24  # enough points for every wave of the density
FILLED = 4  # bands
MESH = 6  # wave vectors along each side of the primitive cell
SURFACE = 2.6  # density of the drawn surface
DATA = Path("media/silicon.npz")


@lru_cache(maxsize=1)
def charge() -> np.ndarray:
    """Density of the filled bands on the grid of the cube."""
    lattice = plane_waves()
    _, states = np.linalg.eigh(hamiltonian(fold(cell_mesh(MESH) @ PRIMITIVE), SILICON))
    coarse = np.zeros((COARSE,) * 3)
    for state in np.moveaxis(states[:, :, :FILLED], 2, 1).reshape(-1, len(lattice)):
        waves = np.zeros(coarse.shape, complex)
        waves[tuple(lattice.T % COARSE)] = state
        coarse += np.abs(np.fft.ifftn(waves)) ** 2
    density = refined(coarse / coarse.mean())
    # The pseudopotential has its origin halfway between two atoms.
    return np.roll(density, GRID // 8, axis=(0, 1, 2))


def refined(coarse: np.ndarray) -> np.ndarray:
    """The same waves on the points of the full grid."""
    kept = np.fft.fftfreq(COARSE, 1 / COARSE).astype(int) % GRID
    waves = np.zeros((GRID,) * 3, complex)
    waves[np.ix_(kept, kept, kept)] = np.fft.fftn(coarse)
    return np.fft.ifftn(waves).real * (GRID / COARSE) ** 3


def cut() -> np.ndarray:
    """Density on the (110) plane: rows go up z, columns along the face diagonal.

    The corner is the middle of a bond, and the plane is one period wide and tall.
    """
    along = (np.arange(GRID + 1) + GRID // 8) % GRID
    return charge()[along, along][:, along].T


def cell() -> dict[str, np.ndarray]:
    """Atoms of the cube, and the ends of its bonds and edges."""
    corners = np.stack(np.meshgrid(*[(0.0, 1.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    faces = np.array([
        (1, 1, 0), (1, 1, 2), (1, 0, 1), (1, 2, 1), (0, 1, 1), (2, 1, 1),
    ]) / 2  # fmt: skip
    inside = np.array([(1, 1, 1), (3, 3, 1), (3, 1, 3), (1, 3, 3)]) / 4
    outside = np.concatenate([corners, faces])
    return {
        "atoms": np.concatenate([outside, inside]),
        "bonds": pairs(inside, outside, np.sqrt(3) / 4),
        "edges": np.unique(np.sort(pairs(corners, corners, 1), axis=1), axis=0),
    }


def pairs(some: np.ndarray, others: np.ndarray, length: float) -> np.ndarray:
    """The points of both lists that are `length` apart, as (pairs, 2, 3)."""
    apart = np.linalg.norm(some[:, None] - others[None], axis=-1)
    first, second = np.nonzero(np.isclose(apart, length))
    return np.stack([some[first], others[second]], axis=1)


def surface() -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles where the density is SURFACE."""
    import pyvista

    closed = np.pad(charge(), ((0, 1),) * 3, mode="wrap")
    grid = pyvista.ImageData(dimensions=closed.shape, spacing=(1 / GRID,) * 3)
    grid["density"] = closed.ravel("F")
    found = grid.contour([SURFACE], scalars="density").triangulate()
    return np.asarray(found.points), found.faces.reshape(-1, 4)[:, 1:]


def band_path() -> tuple[np.ndarray, np.ndarray, list[float]]:
    """L, Γ, X, U and, from K, which is the same state as U, back to Γ."""
    waves, walked, stops = path("LΓXU")
    back, further, ends = path("KΓ")
    return (
        np.concatenate([waves, back[1:]]),
        np.concatenate([walked, stops[-1] + further[1:]]),
        [*stops, stops[-1] + ends[-1]],
    )


if __name__ == "__main__":
    DATA.parent.mkdir(exist_ok=True)
    points, faces = surface()
    np.savez_compressed(DATA, **cell(), points=points, faces=faces)

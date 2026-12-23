"""What the simulated slabs of water give: densities and surface tensions."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.surface_sim import BINS, BOX

FOLDER = Path("media/surface")
BLOCKS = 10
GRAMS = 18.0153  # g/mol
PER_BIN = GRAMS / 602.214 * 1000 / (BOX[0] * BOX[1])  # kg/m³ per molecule and nm


@lru_cache(maxsize=16)
def run(model: str, kelvin: int = 300) -> dict[str, np.ndarray]:
    with np.load(FOLDER / f"{model.replace('/', '-')}-{kelvin}.npz") as data:
        return dict(data)


def tension(pressures: np.ndarray, tall: float = BOX[2]) -> tuple[float, float]:
    """Surface tension in mN/m and its standard error, from pressures in bar."""
    x, y, z = pressures.T
    each = tall / 2 * (z - (x + y) / 2) / 10
    blocks = np.array([part.mean() for part in np.array_split(each, BLOCKS)])
    return float(each.mean()), float(blocks.std(ddof=1) / np.sqrt(BLOCKS))


def gamma(model: str, kelvin: int = 300) -> tuple[float, float]:
    return tension(run(model, kelvin)["pressures"])


def profile(model: str, kelvin: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Heights in nm and the mean density there in kg/m³, the same both ways up."""
    density = run(model, kelvin)["density"] * PER_BIN / np.diff(BINS)
    return (BINS[1:] + BINS[:-1]) / 2, (density + density[::-1]) / 2


def liquid(model: str, kelvin: int = 300) -> float:
    """Density deep inside the slab."""
    heights, density = profile(model, kelvin)
    return float(density[np.abs(heights) < 1].mean())


def heights(shot: np.ndarray) -> np.ndarray:
    """Oxygens of one picture, from the middle of the slab."""
    z = shot[:, 0, 2] - BOX[2] / 2
    z = z - np.median(z)
    return z - BOX[2] * np.round(z / BOX[2])


def real(kelvin: np.ndarray) -> np.ndarray:
    """Surface tension of real water in mN/m, IAPWS R1-76(2014)."""
    left = 1 - np.asarray(kelvin) / 647.096
    return 235.8 * left**1.256 * (1 - 0.625 * left)

"""TIP3P water around and inside a (6,6) carbon nanotube.

`python -m animations.tube_sim` writes `media/tube/long.npz`, a tube of 4 nm that
fills from empty and runs 20 ns, and `media/tube/short-LAMBDA.npz`, a tube of
1.3 nm whose attraction to water is multiplied by LAMBDA. The short tube and the
carbon-oxygen well are those of Hummer et al., Nature 414, 188 (2001).
"""

import argparse
from pathlib import Path

import numpy as np

from animations.water import (
    MODELS,
    STEP,
    context,
    cuda_path,
    molecules,
    system,
)

TURN = 6  # the tube is (TURN, TURN)
BOND = 0.142  # nm
SIDE = np.sqrt(3) * BOND  # also the length of one cell along the axis
RADIUS = 3 * BOND * TURN / (2 * np.pi)
WELL = (0.3275, 0.4785)  # nm, kJ/mol
LONG, SHORT = 17, 6  # cells
STRENGTHS = (1.0, 0.8, 0.76, 0.7, 0.6)
KELVIN = 300
BATH = (3.2, 1.3)  # nm: width of the box, and water beyond each mouth
GAP = 0.31
LOOK = 1.0  # ps between looks inside the tube
SEED = 11


def tube(cells: int) -> np.ndarray:
    """Carbons of the tube around the z axis, its middle at 0."""
    around = np.array([0, 1, 1.5, 2.5]) * BOND
    along = np.array([0, 0, 0.5, 0.5]) * SIDE
    turn = 3 * BOND * np.arange(TURN)
    angle = ((turn[:, None] + around) / RADIUS).ravel()
    ring = np.c_[RADIUS * np.cos(angle), RADIUS * np.sin(angle), np.tile(along, TURN)]
    rings = [ring + (0, 0, SIDE * cell) for cell in range(cells)]
    carbons = np.concatenate(rings)
    carbons[:, 2] -= (carbons[:, 2].min() + carbons[:, 2].max()) / 2
    return carbons


def bath(carbons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Oxygens on a grid clear of the tube, none inside it, and the box."""
    end = carbons[:, 2].max()
    box = np.array([BATH[0], BATH[0], 2 * (end + BATH[1])])
    count = np.round(box / GAP).astype(int)
    steps = [
        (np.arange(n) + 0.5) * wide / n - wide / 2
        for n, wide in zip(count, box, strict=True)
    ]
    grid = np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3)
    clear = (np.hypot(*grid.T[:2]) > RADIUS + 0.28) | (np.abs(grid[:, 2]) > end + 0.28)
    return grid[clear], box


class Gate:
    """Which molecules are inside, and which went all the way through."""

    def __init__(self, count: int, end: float) -> None:
        self.end = end
        self.door = np.zeros(count, int)  # where each came in: -1 or 1, 0 outside
        self.last = np.zeros(count)

    def look(self, oxygens: np.ndarray) -> tuple[np.ndarray, int]:
        height = oxygens[:, 2]
        inside = (np.hypot(*oxygens.T[:2]) < RADIUS) & (np.abs(height) < self.end)
        left = (self.door != 0) & ~inside
        crossed = int((left & (np.sign(height) == -self.door)).sum())
        came = inside & (self.door == 0)
        self.door[left] = 0
        self.door[came] = np.sign(self.last[came]).astype(int)
        self.last = height.copy()
        return inside, crossed


def slant(sites: np.ndarray) -> np.ndarray:
    """Cosine between the dipole of each molecule and the axis."""
    way = sites[:, 1] + sites[:, 2] - 2 * sites[:, 0]
    return way[:, 2] / np.linalg.norm(way, axis=1)


def run(cells: int, strength: float, length: float, keep: float, fill: float) -> dict:
    """Watch the tube for `length` ps and keep every molecule each `keep` ps.

    The first `fill` ps are kept each 0.2 ps, while the tube takes in its water.
    """
    import openmm as mm

    model = MODELS["TIP3P"]
    carbons = tube(cells)
    spots, box = bath(carbons)
    count = len(spots)
    made, force = system(model, count, box)
    size, depth = 2 * WELL[0] - model.size, (strength * WELL[1]) ** 2 / model.depth
    # Springs without strength make the tube one molecule, so that the barostat
    # moves it whole.
    joined = mm.HarmonicBondForce()
    first = made.getNumParticles()
    for index in range(len(carbons)):
        made.addParticle(0)
        force.addParticle(0, size, depth)
        if index:
            joined.addBond(first + index - 1, first + index, 0.1, 0)
    made.addForce(joined)
    press = mm.MonteCarloBarostat(1.0, KELVIN, 25)
    press.setRandomNumberSeed(SEED)
    made.addForce(press)
    sites = molecules(model, spots, np.random.default_rng(SEED))
    where, mover = context(made, KELVIN, SEED)
    where.setPositions(np.concatenate([sites.reshape(-1, 3), carbons]))
    mm.LocalEnergyMinimizer.minimize(where, 10, 500)
    where.setVelocitiesToTemperature(KELVIN, SEED)

    def now() -> tuple[np.ndarray, np.ndarray]:
        state = where.getState(getPositions=True)
        at = state.getPositions(asNumpy=True)._value
        wide = np.diag(state.getPeriodicBoxVectors(asNumpy=True)._value)
        water = at[:first].reshape(count, 3, 3) - (at[first] - carbons[0])
        return water - wide * np.round(water[:, :1] / wide), wide

    gate = Gate(count, carbons[:, 2].max())
    seen = {name: [] for name in ("times", "sites", "boxes")}
    seen |= {name: [] for name in ("inside", "slant", "crossed")}

    def note(time: float, water: np.ndarray, wide: np.ndarray) -> None:
        seen["times"].append(time)
        seen["sites"].append(np.rint(1000 * water).astype(np.int16))  # pm
        seen["boxes"].append(wide)

    note(0, *now())
    for step in range(1, round(fill / 0.2) + 1):
        mover.step(round(0.2 / STEP))
        note(0.2 * step, *now())
    for step in range(1, round(length / LOOK) + 1):
        mover.step(round(LOOK / STEP))
        water, wide = now()
        inside, crossed = gate.look(water[:, 0])
        seen["inside"].append(inside.sum())
        seen["slant"].append(slant(water[inside]).mean() if inside.any() else np.nan)
        seen["crossed"].append(crossed)
        if step % round(keep / LOOK) == 0:
            note(fill + step * LOOK, water, wide)
    return {name: np.array(kept) for name, kept in seen.items()} | {"fill": fill}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/tube"))
    parser.add_argument("--long", type=float, default=20, help="ns")
    parser.add_argument("--short", type=float, default=50, help="ns")
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    plans = {"long": (LONG, 1.0, 1000 * args.long, 2.0, 100.0)}
    for strength in STRENGTHS:
        plans[f"short-{strength:.2f}"] = (
            SHORT,
            strength,
            1000 * args.short,
            10.0,
            0.0,
        )
    for name, plan in plans.items():
        file = args.out / f"{name}.npz"
        if not file.exists():
            np.savez(file, **run(*plan))
            print(file, flush=True)


if __name__ == "__main__":
    main()

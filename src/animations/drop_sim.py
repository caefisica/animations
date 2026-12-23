"""A drop of SPC/E water on graphite, with six strengths of attraction.

`python -m animations.drop_sim` writes `media/drop/drop-LAMBDA.npz`. The
carbon and oxygen parameters are those of Werder et al., J. Phys. Chem. B 107,
1345 (2003), and LAMBDA multiplies the depth of their well.
"""

import argparse
from pathlib import Path

import numpy as np

from animations.water import (
    MODELS,
    STEP,
    context,
    cuda_path,
    lattice,
    molecules,
    places,
    system,
)

CELLS, LAYERS = (41, 24), 3
SIDE, GAP = 0.246, 0.335  # nm, the graphite cell and the space between sheets
TALL = 12.0
WELL = (0.319, 0.392)  # nm, kJ/mol
COUNT = 2201
KELVIN = 300
STRENGTHS = (1.0, 0.5, 0.75, 1.25, 1.5, 2.0)
KEEP = 10.0  # ps between saved frames
SEED = 7


def graphite() -> tuple[np.ndarray, np.ndarray]:
    """Carbons of the sheets, the highest at z = 0, and the periodic box."""
    long = np.sqrt(3) * SIDE
    cell = np.array(
        [(0, 0), (SIDE / 2, long / 6), (SIDE / 2, long / 2), (0, 2 * long / 3)]
    )
    grid = np.stack(np.meshgrid(*map(np.arange, CELLS), indexing="ij"), -1)
    sheet = (grid.reshape(-1, 1, 2) * (SIDE, long) + cell).reshape(-1, 2)
    box = np.array([CELLS[0] * SIDE, CELLS[1] * long, TALL])
    sheets = [
        np.c_[
            (sheet + (0, layer % 2 * long / 3)) % box[:2],
            np.full(len(sheet), -layer * GAP),
        ]
        for layer in range(LAYERS)
    ]
    return np.concatenate(sheets), box


def run(strength: float, length: float) -> np.ndarray:
    """O and H positions of every molecule, every KEEP ps."""
    import openmm as mm

    model = MODELS["SPC/E"]
    carbons, box = graphite()
    made, force = system(model, COUNT, box, reach=1.2)
    force.setUseDispersionCorrection(False)
    # The mixing rules of the force turn these into the carbon-oxygen well.
    size, depth = 2 * WELL[0] - model.size, (strength * WELL[1]) ** 2 / model.depth
    for _ in carbons:
        made.addParticle(0)
        force.addParticle(0, size, depth)
    rng = np.random.default_rng(SEED)
    spots = lattice(COUNT, np.array([box[0] / 2, box[1] / 2, 0]))
    spots[:, 2] += 0.32 - spots[:, 2].min()
    sites = molecules(model, spots, rng)
    where, mover = context(made, KELVIN, SEED)
    where.setPositions(np.concatenate([sites.reshape(-1, 3), carbons]))
    mm.LocalEnergyMinimizer.minimize(where, 10, 500)
    where.setVelocitiesToTemperature(KELVIN, SEED)
    kept = []
    for frame in range(round(length / KEEP) + 1):
        if frame:
            mover.step(round(KEEP / STEP))
        now = places(where)[: COUNT * model.sites]
        kept.append(now.reshape(COUNT, model.sites, 3)[:, :3].astype(np.float32))
    return np.array(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/drop"))
    parser.add_argument("--ns", type=float, default=10)
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    for strength in STRENGTHS:
        file = args.out / f"drop-{strength:.2f}.npz"
        if not file.exists():
            np.savez(file, paths=run(strength, 1000 * args.ns), box=graphite()[1])
            print(file, flush=True)


if __name__ == "__main__":
    main()

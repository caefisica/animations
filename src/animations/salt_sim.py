"""A crystal of table salt that dissolves in SPC/E water.

`python -m animations.salt_sim` writes `media/salt/salt.npz`. The ions are
those of Joung and Cheatham, J. Phys. Chem. B 112, 9020 (2008), for SPC/E.
"""

import argparse
from pathlib import Path

import numpy as np

from animations.water import (
    MODELS,
    STEP,
    Water,
    context,
    cuda_path,
    lattice,
    molecules,
    places,
    system,
)

SIDE, SPACING = 6, 0.282  # ions along an edge, and nm between them
COUNT = 9686  # molecules of water
SODIUM = (22.99, 1, 0.21595, 1.475465)  # mass, charge, nm, kJ/mol
CHLORIDE = (35.45, -1, 0.483045, 0.053493)
KELVIN, BAR = 300, 1.0
SETTLE = 50.0  # ps with the ions held
CLOSE, CLOSE_FOR = 0.2, 500.0  # ps between frames, and until when
APART = 2.0  # ps between frames later
WET = 10  # later frames per frame with water
SHELL = 0.42  # nm, water this near an ion is saved
SEED = 11


def crystal() -> tuple[np.ndarray, np.ndarray]:
    """Grid places of the ions, centred, and which of them are sodium."""
    grid = np.stack(np.meshgrid(*3 * [np.arange(SIDE)], indexing="ij"), -1)
    grid = grid.reshape(-1, 3)
    return SPACING * (grid - (SIDE - 1) / 2), grid.sum(1) % 2 == 0


def start(model: Water, box: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """The molecules around the crystal, and the ions."""
    ions = crystal()[0] + box / 2
    spots = lattice(22**3, np.full(3, box / 2), box / 22)
    edge = (SIDE - 1) / 2 * SPACING + 0.3
    outside = spots[np.abs(spots - box / 2).max(1) > edge]
    chosen = rng.choice(len(outside), COUNT, replace=False)
    return molecules(model, outside[chosen], rng), ions


def near(waters: np.ndarray, ions: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Molecules whose oxygen is within SHELL of an ion."""
    close = np.zeros(len(waters), bool)
    for ion in ions:
        gap = waters[:, 0] - ion
        gap -= box * np.round(gap / box)
        close |= (gap**2).sum(1) < SHELL**2
    return np.flatnonzero(close)


def run(length: float) -> dict[str, np.ndarray]:
    """Ions of every frame, and the water around them in the wet frames."""
    import openmm as mm

    model, rng = MODELS["SPC/E"], np.random.default_rng(SEED)
    box = 6.7
    waters, ions = start(model, box, rng)
    made, force = system(model, COUNT, np.full(3, box))
    first = made.getNumParticles()
    kinds = [SODIUM if sodium else CHLORIDE for sodium in crystal()[1]]
    for _, *rest in kinds:
        made.addParticle(0)
        force.addParticle(*rest)
    where, mover = context(made, KELVIN, SEED)
    where.setPositions(np.concatenate([waters.reshape(-1, 3), ions]))
    mm.LocalEnergyMinimizer.minimize(where, 10, 500)
    where.setVelocitiesToTemperature(KELVIN, SEED)
    mover.step(round(SETTLE / STEP))
    settled = places(where)

    for index, (mass, *_) in enumerate(kinds):
        made.setParticleMass(first + index, mass)
    made.addForce(mm.MonteCarloBarostat(BAR, KELVIN))
    where, mover = context(made, KELVIN, SEED)
    where.setPositions(settled)
    where.setVelocitiesToTemperature(KELVIN, SEED)

    early = np.arange(0, min(length, CLOSE_FOR) + 1e-6, CLOSE)
    times = np.concatenate([early, np.arange(early[-1] + APART, length + 1e-6, APART)])
    paths, boxes, wet, who, water = [], [], [], [], []
    now = 0
    for frame, time in enumerate(times):
        ahead = round(time / STEP) - now
        if ahead:
            mover.step(ahead)
            now += ahead
        state = where.getState(getPositions=True)
        sites = state.getPositions(asNumpy=True)._value
        sides = np.diag(state.getPeriodicBoxVectors(asNumpy=True)._value)
        paths.append(sites[first:].astype(np.float32))
        boxes.append(sides)
        if frame < len(early) or (frame - len(early)) % WET == 0:
            all_water = sites[:first].reshape(COUNT, model.sites, 3)[:, :3]
            chosen = near(all_water, sites[first:], sides)
            wet.append(frame)
            who.append(chosen.astype(np.int16))
            water.append(all_water[chosen].astype(np.float32))
    return {
        "times": times,
        "paths": np.array(paths),
        "boxes": np.array(boxes),
        "wet": np.array(wet),
        "ends": np.cumsum([len(w) for w in who]),
        "who": np.concatenate(who),
        "water": np.concatenate(water),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/salt"))
    parser.add_argument("--ns", type=float, default=20)
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "salt.npz"
    np.savez(file, **run(1000 * args.ns))
    print(file, flush=True)


if __name__ == "__main__":
    main()

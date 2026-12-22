"""Ice growing into supercooled water from two fronts: TIP4P/Ice with OpenMM.

The c axis points out of the page (y), so the rings of six show, and ice grows
along z, the [11-20] direction. Lengths are in nm and times in ps.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from animations.water import MODELS, STEP, context, cuda_path, places, system

A, C = 0.4538, 0.7380  # cell of ice Ih in this model, 0.906 g/cm³
CELLS = (5, 5, 24)  # across, deep, along the growth
MODEL = MODELS["TIP4P/Ice"]
MOLTEN = 0.5  # share of the box melted at the start
KEEP = 40.0  # ps between saved frames
SEED = 5


def oxygens() -> tuple[np.ndarray, np.ndarray]:
    """Eight molecules in a rectangular cell, repeated, and the box."""
    wide, bond = np.sqrt(3) * A, 3 / 8 * C
    low = np.array([[0, 0, 0], [wide / 2, 0, A / 2]])
    side = np.array([wide / 3, 0, 0])
    layer = np.vstack([low, low + side + [0, C / 2 - bond, 0]])
    mirror = layer * [1, -1, 1] + [0, C - bond, 0]
    cell = np.vstack([layer, mirror])
    sizes = np.array([wide, C, A])
    grid = np.stack(np.meshgrid(*map(np.arange, CELLS), indexing="ij"), -1)
    spots = (grid.reshape(-1, 1, 3) * sizes + cell).reshape(-1, 3)
    box = sizes * CELLS
    return spots % box, box


def wrapped(step: np.ndarray, box: np.ndarray) -> np.ndarray:
    return step - box * np.round(step / box)


def bonds(spots: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Pairs of neighbours, four around each oxygen."""
    pairs = []
    for index, spot in enumerate(spots):
        reach = np.linalg.norm(wrapped(spots - spot, box), axis=1)
        near = np.flatnonzero((reach < 0.31) & (np.arange(len(spots)) > index))
        pairs += [(index, other) for other in near]
    return np.array(pairs)


def donors(
    pairs: np.ndarray, spots: np.ndarray, box: np.ndarray, rng: np.random.Generator
) -> list[list[int]]:
    """Which two neighbours each oxygen gives its hydrogens to.

    Random closed walks over the bonds obey the ice rules: a walk leaves an oxygen
    as often as it enters. Each walk runs the way that cancels the net dipole.
    """
    open_bonds = [set() for _ in spots]
    for a, b in pairs:
        open_bonds[a].add(int(b))
        open_bonds[b].add(int(a))
    gives = [[] for _ in spots]
    dipole = np.zeros(3)
    for first in rng.permutation(len(spots)):
        while open_bonds[first]:
            walk, at = [int(first)], int(first)
            while True:
                to = int(rng.choice(sorted(open_bonds[at])))
                open_bonds[at].remove(to)
                open_bonds[to].remove(at)
                walk.append(to)
                at = to
                if at == first:
                    break
            path = spots[walk]
            along = wrapped(np.diff(path, axis=0), box).sum(0)
            if along @ dipole > 0:
                walk, along = walk[::-1], -along
            dipole += along
            for a, b in pairwise(walk):
                gives[a].append(b)
    return gives


def crystal(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sites of a proton-disordered crystal, shape (molecules, sites, 3), and its box."""
    spots, box = oxygens()
    gives = donors(bonds(spots, box), spots, box, rng)
    sites = np.empty((len(spots), MODEL.sites, 3))
    for index, (spot, (one, two)) in enumerate(zip(spots, gives, strict=True)):
        to = wrapped(spots[[one, two]] - spot, box)
        to /= np.linalg.norm(to, axis=1)[:, None]
        middle = to.sum(0) / np.linalg.norm(to.sum(0))
        across = (to[0] - to[1]) / np.linalg.norm(to[0] - to[1])
        half = np.radians(MODEL.angle) / 2
        arms = [np.cos(half) * middle + s * np.sin(half) * across for s in (1, -1)]
        ends = [spot + MODEL.bond * arm for arm in arms]
        sites[index] = [spot, *ends, spot + MODEL.offset * middle]
    return sites, box


def half_melted(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Heat the middle of the crystal while the rest is held."""
    sites, box = crystal(rng)
    outer = np.abs(sites[:, 0, 2] / box[2] - 0.5) > MOLTEN / 2
    made, _ = system(MODEL, len(sites), box, outer)
    for hot, steps in ((500, 25_000), (300, 50_000), (260, 12_500)):
        where, mover = context(made, hot, SEED)
        where.setPositions(sites.reshape(-1, 3))
        where.setVelocitiesToTemperature(hot, SEED)
        mover.step(steps)
        sites = places(where).reshape(sites.shape)
        del where, mover
    return sites, box


def grow(sites: np.ndarray, box: np.ndarray, kelvin: float, length: float):
    """Yield O and H positions and the box every KEEP ps, at 1 bar along z."""
    import openmm as mm

    made, _ = system(MODEL, len(sites), box)
    made.addForce(
        mm.MonteCarloAnisotropicBarostat(
            mm.Vec3(1, 1, 1), kelvin, False, False, True, 50
        )
    )
    where, mover = context(made, kelvin, SEED)
    where.setPositions(sites.reshape(-1, 3))
    where.setVelocitiesToTemperature(kelvin, SEED)
    for frame in range(round(length / KEEP) + 1):
        if frame:
            mover.step(round(KEEP / STEP))
        state = where.getState(getPositions=True)
        now = state.getPositions(asNumpy=True)._value.reshape(sites.shape)[:, :3]
        size = np.diag(state.getPeriodicBoxVectors(asNumpy=True)._value)
        yield now.astype(np.float32), size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/ice"))
    parser.add_argument("--kelvin", type=int, nargs="*", default=(250, 260, 240, 230))
    parser.add_argument("--ns", type=float, default=40)
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    start = args.out / "start.npz"
    if not start.exists():
        sites, box = half_melted(np.random.default_rng(SEED))
        np.savez(start, sites=sites, box=box)
    with np.load(start) as saved:
        sites, box = saved["sites"], saved["box"]
    for kelvin in args.kelvin:
        run = args.out / f"ice-{kelvin}.npz"
        if run.exists():
            continue
        paths, boxes = zip(*grow(sites, box, kelvin, 1000 * args.ns), strict=True)
        np.savez(run, paths=np.array(paths), boxes=np.array(boxes))
        print(run, flush=True)


if __name__ == "__main__":
    main()

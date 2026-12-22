"""Monte Carlo of the iron spins of maghemite, in bulk and in a 4 nm particle.

`python -m animations.maghemite_sim bulk` prints the Binder cumulants that give
the ordering temperature of the bulk, and `... particle` writes
`media/maghemite/maghemite.npz`. The ratios between the exchange constants are
those of Moreno et al., J. Phys. Condens. Matter 33, 175802 (2021); SCALE sets
the bulk ordering temperature to 950 K.
"""

import argparse
import itertools
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CELL = 0.835  # nm
BOLTZMANN = 1.380649e-23
SCALE = 1.108
AA, BB, AB = (SCALE * 1e-22 * j / BOLTZMANN for j in (-6.31, 9.76, -50.7))  # K
# 4.7 kJ/m3 shared by the 24 cations of a cell.
ANISOTROPY = 4.7e3 * (CELL * 1e-9) ** 3 / 24 / BOLTZMANN
MAGNETON = 9.2740100783e-24 / BOLTZMANN

FACES = np.array([(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)])
A_SITES = np.concatenate([FACES, FACES + 0.25])
B_SITES = ((0.625 + FACES[:, None] / 2 + FACES[None]) % 1).reshape(-1, 3)
DIAMETER = 4.0  # nm, between opposite square faces
# In cells. About this centre the particle holds 406 A and 933 B sites.
CORNER = np.array([0.625, 0.875, 0.375])
CENTRE = CORNER + 2.5 + np.array([1, -1, -1]) / 48

KELVINS = np.arange(0, 1401, 10)
CHAINS, SETTLE, MEASURE = 5, 10_000, 40_000


def block(cells: int, start: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Cations of a cube of cells whose lowest corner is `start`, A sites first."""
    corners = np.array(list(itertools.product(range(cells), repeat=3)))
    sites = np.concatenate(
        [(corners[:, None] + kind).reshape(-1, 3) for kind in (A_SITES, B_SITES)]
    )
    return (sites - start) % cells + start, np.arange(len(sites)) < 8 * cells**3


def inside(sites: np.ndarray) -> np.ndarray:
    """Sites within the truncated octahedron."""
    away, half = np.abs(sites - CENTRE), DIAMETER / CELL / 2
    return (away.max(1) <= half) & (away.sum(1) <= 1.5 * half)


def window() -> tuple[np.ndarray, np.ndarray]:
    """The block of 5 x 5 x 5 cells that the particle is cut from.

    The nudge decides which of two opposite faces keeps the sites on it.
    """
    return block(5, CORNER + np.array([0.01, -0.01, -0.01]))


def particle() -> tuple[np.ndarray, np.ndarray]:
    sites, tetrahedral = window()
    kept = inside(sites)
    return sites[kept], tetrahedral[kept]


def bonds(
    sites: np.ndarray, tetrahedral: np.ndarray, period: int | None = None
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Groups of sites that share no bond: (sites, neighbours, exchange).

    A missing neighbour is the index one past the last site.
    """
    count = len(sites)
    near: list[list[int]] = []
    for site, kind in zip(sites, tetrahedral, strict=True):
        away = sites - site
        if period:
            away -= period * np.round(away / period)
        reach = np.linalg.norm(away, axis=1)
        same = np.sqrt(3) / 4 if kind else np.sqrt(2) / 4
        ends = np.where(tetrahedral == kind, same, np.sqrt(11) / 8)
        near.append(np.flatnonzero(np.abs(reach - ends) < 1e-3).tolist())
    colour = np.full(count, -1)
    for site in range(count):
        taken = {colour[other] for other in near[site]}
        colour[site] = next(c for c in range(count) if c not in taken)
    groups = []
    for kind, shade in itertools.product((True, False), range(colour.max() + 1)):
        chosen = np.flatnonzero((colour == shade) & (tetrahedral == kind))
        if not len(chosen):
            continue
        most = max(len(near[site]) for site in chosen)
        table = np.full((len(chosen), most), count)
        for row, site in enumerate(chosen):
            table[row, : len(near[site])] = near[site]
        other = np.append(tetrahedral, False)[table]
        strength = np.where(other == kind, AA if kind else BB, AB)
        strength[table == count] = 0
        groups.append((chosen, table, strength.astype(np.float32)))
    return groups


def sweep(spins, groups, kelvins, width, rng) -> None:
    """One attempt per site, with one of the three Hinzke-Nowak moves."""
    chains = spins.shape[2]
    for sites, table, strength in groups:
        field = np.zeros((len(sites), 3, chains), np.float32)
        for column in range(table.shape[1]):
            field += strength[:, column, None, None] * spins[table[:, column]]
        old = spins[sites]
        move = rng.integers(3)
        if move == 0:
            new = -old
        else:
            new = rng.standard_normal(old.shape, np.float32)
            if move == 2:
                new = old + width * new
            new /= np.sqrt((new**2).sum(1, keepdims=True))
        gain = ((new - old) * field).sum(1)
        gain += ANISOTROPY * (new[:, 2] ** 2 - old[:, 2] ** 2)
        luck = -rng.standard_exponential(gain.shape, np.float32)
        taken = gain > luck * kelvins
        spins[sites] = np.where(taken[:, None], new, old)


def chain(groups, tetrahedral, settle: int, measure: int, job):
    """Moments of |m| and the last spins of one bundle of chains."""
    seed, kelvins = job
    rng = np.random.default_rng((2026, seed))
    kelvins = np.maximum(kelvins, 1e-3).astype(np.float32)
    width = (0.08 * (kelvins / MAGNETON) ** 0.2).astype(np.float32)
    spins = np.zeros((len(tetrahedral) + 1, 3, len(kelvins)), np.float32)
    spins[:-1, 2] = np.where(tetrahedral, 1, -1)[:, None]
    powers = np.zeros((3, len(kelvins)))
    for step in range(settle + measure):
        sweep(spins, groups, kelvins, width, rng)
        if step >= settle:
            size = np.linalg.norm(spins[:-1].mean(0, dtype=float), axis=0)
            powers += size, size**2, size**4
    return powers / measure, spins[:-1].transpose(2, 0, 1).copy()


def spread(groups, tetrahedral, kelvins, settle, measure, workers):
    """Run every temperature, dealt out so that each worker gets a like share."""
    deals = [np.arange(start, len(kelvins), workers) for start in range(workers)]
    work = partial(chain, groups, tetrahedral, settle, measure)
    with Pool(workers) as pool:
        parts = pool.map(work, [(i, kelvins[deal]) for i, deal in enumerate(deals)], 1)
    order = np.argsort(np.concatenate(deals))
    powers = np.concatenate([part[0] for part in parts], axis=1)[:, order]
    return powers, np.concatenate([part[1] for part in parts])[order]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("bulk", "particle"))
    parser.add_argument("--out", type=Path, default=Path("media/maghemite"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--settle", type=int, default=SETTLE)
    parser.add_argument("--measure", type=int, default=MEASURE)
    parser.add_argument("--cells", type=int, nargs="+", default=(4, 6))
    parser.add_argument("--kelvins", type=float, nargs=3, default=(900, 1000, 10))
    options = parser.parse_args()
    lengths = options.settle, options.measure, options.workers
    if options.what == "bulk":
        first, last, step = options.kelvins
        kelvins = np.repeat(np.arange(first, last + step / 2, step), CHAINS)
        for cells in options.cells:
            sites, tetrahedral = block(cells)
            groups = bonds(sites, tetrahedral, cells)
            _, square, fourth = spread(groups, tetrahedral, kelvins, *lengths)[0]
            binder = (1 - fourth / (3 * square**2)).reshape(-1, CHAINS)
            for kelvin, row in zip(kelvins[::CHAINS], binder, strict=True):
                error = row.std(ddof=1) / np.sqrt(CHAINS)
                print(f"{cells} {kelvin:7.1f} {row.mean():.4f} {error:.4f}", flush=True)
        return
    sites, tetrahedral = particle()
    kelvins = np.repeat(KELVINS, CHAINS).astype(float)
    groups = bonds(sites, tetrahedral)
    (mean, square, _), spins = spread(groups, tetrahedral, kelvins, *lengths)
    with np.errstate(divide="ignore", invalid="ignore"):
        answer = np.where(kelvins > 0, (square - mean**2) / kelvins, 0)
    options.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        options.out / "maghemite.npz",
        sites=sites,
        tetrahedral=tetrahedral,
        kelvins=KELVINS,
        moment=mean.reshape(-1, CHAINS),
        answer=answer.reshape(-1, CHAINS),
        spins=spins[::CHAINS],
    )


if __name__ == "__main__":
    main()

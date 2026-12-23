"""Slabs of water between two vacuums: their density and their pressure.

`python -m animations.surface_sim` writes `media/surface/MODEL-K.npz` for five
water models at 300 K and for TIP4P/2005 from 250 to 550 K. A free surface
pulls along the page, so the pressure across the slab exceeds the pressure
along it, and the difference gives the surface tension.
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
    molecules,
    places,
    system,
)

BOX = np.array([4.0, 4.0, 12.0])
COUNT = 2165
SETTLE = 200  # ps before anything is kept
SAMPLE = 0.2  # ps between pressures
FILMED = 2.0  # ps between saved pictures
BINS = np.linspace(-6, 6, 241)
BEST = "TIP4P/2005"
WARMTHS = (250, 300, 350, 400, 450, 500, 550)
RUNS = [(BEST, 300), *((m, 300) for m in MODELS if m not in (BEST, "TIP4P/Ice"))]
RUNS += [(BEST, warmth) for warmth in WARMTHS if warmth != 300]
SEED = 11


def slab(model: Water, rng: np.random.Generator) -> np.ndarray:
    """Molecules on a loose grid that fills the middle of the box."""
    across, tall = 13, int(np.ceil(COUNT / 13**2))
    grid = np.stack(
        np.meshgrid(
            np.arange(tall), np.arange(across), np.arange(across), indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)[:COUNT, ::-1]
    spots = (grid + 0.5) * [BOX[0] / across, BOX[1] / across, 0.31]
    spots[:, 2] += BOX[2] / 2 - spots[:, 2].mean()
    return molecules(model, spots, rng)


def run(model: Water, kelvin: float, length: float, pictures: int) -> dict:
    import openmm as mm

    made, _ = system(model, COUNT, BOX, whole=True)
    # Its frequency is 0: it never moves the walls, it only measures.
    gauge = mm.MonteCarloAnisotropicBarostat(
        mm.Vec3(1, 1, 1), kelvin, True, True, True, 0
    )
    made.addForce(gauge)
    made.addForce(mm.CMMotionRemover(100))
    where, mover = context(made, kelvin, SEED)
    where.setPositions(slab(model, np.random.default_rng(SEED)).reshape(-1, 3))
    mm.LocalEnergyMinimizer.minimize(where, 10, 500)
    where.setVelocitiesToTemperature(kelvin, SEED)
    mover.step(round(SETTLE / STEP))
    pressures, shots = [], []
    density = np.zeros(len(BINS) - 1)
    first = None
    every = round(FILMED / SAMPLE)
    for sample in range(round(length / SAMPLE)):
        sites = places(where).reshape(COUNT, model.sites, 3)
        height = sites[:, 0, 2] - BOX[2] / 2
        counts = np.histogram(height - np.median(height), BINS)[0]
        density += counts
        first = counts if first is None else first
        if sample % every == 0 and len(shots) < pictures:
            shots.append(sites[:, :3].astype(np.float32))
        pressures.append(gauge.computeCurrentPressure(where)._value)
        mover.step(round(SAMPLE / STEP))
    return {
        "pressures": np.array(pressures),  # bar
        "density": density / len(pressures),
        "moment": first,
        "shots": np.array(shots),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/surface"))
    parser.add_argument("--ns", type=float, default=8)
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, kelvin in RUNS:
        file = args.out / f"{name.replace('/', '-')}-{kelvin}.npz"
        if file.exists():
            continue
        pictures = 600 if (name, kelvin) == (BEST, 300) else 100
        kept = run(MODELS[name], kelvin, 1000 * args.ns, pictures)
        np.savez(file, **kept)
        x, y, z = kept["pressures"].mean(0)
        print(file, f"{BOX[2] / 2 * (z - (x + y) / 2) / 10:.1f} mN/m", flush=True)


if __name__ == "__main__":
    main()

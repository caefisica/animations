"""Rigid water models for OpenMM. Lengths are in nm, energies in kJ/mol, times in ps."""

import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Water(NamedTuple):
    size: float  # Lennard-Jones, on the oxygen
    depth: float
    charge: float  # on each hydrogen
    bond: float
    angle: float  # degrees
    offset: float = 0  # from the oxygen to the negative charge

    @property
    def sites(self) -> int:
        """O, H, H, and the charge site when it is not on the oxygen."""
        return 4 if self.offset else 3


MODELS = {
    "TIP3P": Water(0.315061, 0.6364, 0.417, 0.09572, 104.52),
    "SPC/E": Water(0.316557, 0.650194, 0.4238, 0.1, 109.47),
    "TIP4P-Ew": Water(0.316435, 0.680946, 0.52422, 0.09572, 104.52, 0.0125),
    "OPC": Water(0.316655, 0.89036, 0.67914, 0.08724, 103.6, 0.01594),
    "TIP4P/2005": Water(0.31589, 0.7749, 0.5564, 0.09572, 104.52, 0.01546),
    "TIP4P/Ice": Water(0.31668, 0.88211, 0.5897, 0.09572, 104.52, 0.01577),
}
MASSES = (12.016, 3.0, 3.0, 0.0)  # hydrogens made heavy for the long step
STEP = 0.004


def molecules(model: Water, oxygens: np.ndarray, rng: np.random.Generator):
    """Sites of water molecules turned at random, shape (molecules, sites, 3)."""
    way = rng.normal(size=(len(oxygens), 2, 3))
    middle = way[:, 0] / np.linalg.norm(way[:, 0], axis=1, keepdims=True)
    across = way[:, 1] - (way[:, 1] * middle).sum(1, keepdims=True) * middle
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    half = np.radians(model.angle) / 2
    arms = [
        model.bond * (np.cos(half) * middle + side * np.sin(half) * across)
        for side in (1, -1)
    ]
    sites = [oxygens, oxygens + arms[0], oxygens + arms[1]]
    if model.offset:
        sites.append(oxygens + model.offset * middle)
    return np.stack(sites, 1)


def system(
    model: Water,
    count: int,
    box: np.ndarray,
    frozen: np.ndarray | None = None,
    reach: float = 1.0,
    whole: bool = False,
):
    """`count` molecules in a periodic box, and their force.

    Molecules marked `frozen` do not move. `whole` sums the Lennard-Jones
    attraction over all distances, which a free surface needs.
    """
    import openmm as mm

    made = mm.System()
    made.setDefaultPeriodicBoxVectors(*np.diag(box))
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.LJPME if whole else force.PME)
    force.setCutoffDistance(reach)
    force.setUseDispersionCorrection(not whole)
    half = np.radians(model.angle) / 2
    share = model.offset / (2 * model.bond * np.cos(half))
    sites = model.sites
    for index in range(count):
        o = sites * index
        still = frozen is not None and frozen[index]
        for mass in MASSES[:sites]:
            made.addParticle(0.0 if still else mass)
        if not still:
            made.addConstraint(o, o + 1, model.bond)
            made.addConstraint(o, o + 2, model.bond)
            made.addConstraint(o + 1, o + 2, 2 * model.bond * np.sin(half))
            if model.offset:
                weights = (1 - 2 * share, share, share)
                made.setVirtualSite(
                    o + 3, mm.ThreeParticleAverageSite(o, o + 1, o + 2, *weights)
                )
        lone = -2 * model.charge
        force.addParticle(0 if model.offset else lone, model.size, model.depth)
        for charge in (model.charge, model.charge, lone)[: sites - 1]:
            force.addParticle(charge, 0.1, 0)
        for a in range(sites):
            for b in range(a):
                force.addException(o + a, o + b, 0, 0.1, 0)
    made.addForce(force)
    return made, force


def cuda_path() -> None:
    """Let Windows find the CUDA libraries that pip installed."""
    if os.name == "nt":
        for folder in Path(sys.prefix, "Lib/site-packages/nvidia").glob("*/bin"):
            os.environ["PATH"] = f"{folder};{os.environ['PATH']}"
            os.add_dll_directory(str(folder))


def context(made, kelvin: float, seed: int):
    """A context on the fastest platform there is, and its integrator."""
    import openmm as mm

    names = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    name = next(n for n in ("CUDA", "OpenCL", "CPU") if n in names)
    extra = {} if name == "CPU" else {"Precision": "mixed"}
    mover = mm.LangevinMiddleIntegrator(kelvin, 0.5, STEP)
    mover.setRandomNumberSeed(seed)
    return mm.Context(made, mover, mm.Platform.getPlatformByName(name), extra), mover


def places(where) -> np.ndarray:
    return where.getState(getPositions=True).getPositions(asNumpy=True)._value


def lattice(count: int, middle: np.ndarray, gap: float = 0.31) -> np.ndarray:
    """The `count` points of a cubic grid nearest to `middle`, in a cube."""
    wide = int(np.ceil(count ** (1 / 3)))
    grid = np.stack(np.meshgrid(*3 * [np.arange(wide)], indexing="ij"), -1)
    spots = gap * (grid.reshape(-1, 3)[:count] - (wide - 1) / 2)
    return spots + middle

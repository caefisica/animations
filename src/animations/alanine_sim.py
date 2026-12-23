"""Scan and shake alanine dipeptide in vacuum.

`uv run --group md python -m animations.alanine_sim` writes
`media/alanine/scan.npz`, the lowest energy and its geometry for each pair of
angles φ and ψ, and `media/alanine/motion.npz`, the angles during 20 ns at 300 K.
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openmm
from openmm import app, unit

OUT = Path("media/alanine")
STEP = 5  # degrees between points of the scan
ANGLES = np.arange(-180, 180, STEP)
HOLD = 2e4  # kJ/mol/rad², keeps φ and ψ in place during a relaxation
KELVIN, NS, FS, KEEP = 300, 20.0, 1.0, 0.1  # KEEP in ps

# Atom, its element, and the atoms, length (Å), angle and dihedral that place it.
BUILD = {
    "ACE": [
        ("CH3", "C", None),
        ("C", "C", ("ACE.CH3", 1.52)),
        ("O", "O", ("ACE.C", 1.23, "ACE.CH3", 120)),
        ("H1", "H", ("ACE.CH3", 1.09, "ACE.C", 109.5, "ACE.O", 0)),
        ("H2", "H", ("ACE.CH3", 1.09, "ACE.C", 109.5, "ACE.O", 120)),
        ("H3", "H", ("ACE.CH3", 1.09, "ACE.C", 109.5, "ACE.O", 240)),
    ],
    "ALA": [
        ("N", "N", ("ACE.C", 1.34, "ACE.CH3", 116, "ACE.O", 180)),
        ("H", "H", ("ALA.N", 1.01, "ACE.C", 120, "ACE.O", 180)),
        ("CA", "C", ("ALA.N", 1.45, "ACE.C", 122, "ACE.O", 0)),
        ("C", "C", ("ALA.CA", 1.52, "ALA.N", 110, "ACE.C", -80)),
        ("CB", "C", ("ALA.CA", 1.53, "ALA.N", 110, "ALA.C", -122)),
        ("HA", "H", ("ALA.CA", 1.09, "ALA.N", 109, "ALA.C", 119)),
        ("HB1", "H", ("ALA.CB", 1.09, "ALA.CA", 109.5, "ALA.N", 60)),
        ("HB2", "H", ("ALA.CB", 1.09, "ALA.CA", 109.5, "ALA.N", 180)),
        ("HB3", "H", ("ALA.CB", 1.09, "ALA.CA", 109.5, "ALA.N", 300)),
        ("O", "O", ("ALA.C", 1.23, "ALA.CA", 120, "ALA.N", -110)),
    ],
    "NME": [
        ("N", "N", ("ALA.C", 1.34, "ALA.CA", 116, "ALA.O", 180)),
        ("H", "H", ("NME.N", 1.01, "ALA.C", 120, "ALA.O", 180)),
        ("C", "C", ("NME.N", 1.45, "ALA.C", 122, "ALA.O", 0)),
        ("H1", "H", ("NME.C", 1.09, "NME.N", 109.5, "ALA.C", 60)),
        ("H2", "H", ("NME.C", 1.09, "NME.N", 109.5, "ALA.C", 180)),
        ("H3", "H", ("NME.C", 1.09, "NME.N", 109.5, "ALA.C", 300)),
    ],
}
NAMES = [f"{residue}.{atom[0]}" for residue in BUILD for atom in BUILD[residue]]
PHI = [NAMES.index(name) for name in ("ACE.C", "ALA.N", "ALA.CA", "ALA.C")]
PSI = [NAMES.index(name) for name in ("ALA.N", "ALA.CA", "ALA.C", "NME.N")]


def unitary(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def dihedral(sites: np.ndarray, atoms: list[int]) -> np.ndarray:
    """The angle about the middle bond, in degrees."""
    a, b, c, d = np.moveaxis(sites[..., atoms, :], -2, 0)
    axis = (c - b) / np.linalg.norm(c - b, axis=-1, keepdims=True)
    left, right = np.cross(b - a, axis), np.cross(axis, d - c)
    sine = (np.cross(left, right) * axis).sum(-1)
    return np.degrees(np.arctan2(sine, (left * right).sum(-1)))


def molecule() -> tuple[app.Topology, np.ndarray]:
    """Ace-Ala-NMe, L form, with rough bond lengths and angles. In nm."""
    topology, placed, atoms = app.Topology(), {}, {}
    chain = topology.addChain()
    for residue, rows in BUILD.items():
        group = topology.addResidue(residue, chain)
        for name, element, rule in rows:
            tag = f"{residue}.{name}"
            atoms[tag] = topology.addAtom(
                name, app.element.Element.getBySymbol(element), group
            )
            if rule is None:
                placed[tag] = np.zeros(3)
                continue
            topology.addBond(atoms[rule[0]], atoms[tag])
            near, length, *rest = rule
            if not rest:
                placed[tag] = placed[near] + [length, 0, 0]
                continue
            back, angle, *turn = rest
            far, twist = turn or (None, 0)
            along = unitary(placed[near] - placed[back])
            aside = placed[far] - placed[back] if far else np.array([0, 1.0, 0])
            aside = unitary(aside - along * (aside @ along))
            bend, twist = np.radians(angle), np.radians(twist)
            out = np.cos(twist) * aside + np.sin(twist) * np.cross(along, aside)
            placed[tag] = placed[near] + length * (
                -np.cos(bend) * along + np.sin(bend) * out
            )
    return topology, np.array(list(placed.values())) / 10


def force_field(topology: app.Topology, held: bool) -> openmm.System:
    system = app.ForceField("amber99sbildn.xml").createSystem(
        topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
    )
    if held:
        turn = openmm.CustomTorsionForce("hold*(1-cos(theta-goal))")
        turn.addGlobalParameter("hold", HOLD)
        turn.addPerTorsionParameter("goal")
        for atoms in (PHI, PSI):
            turn.addTorsion(*atoms, [0.0])
        turn.setForceGroup(1)
        system.addForce(turn)
    return system


class Bench:
    """The molecule with φ and ψ held where they are asked to be."""

    def __init__(self) -> None:
        topology, self.start = molecule()
        system = force_field(topology, held=True)
        self.turn = system.getForce(system.getNumForces() - 1)
        platform = openmm.Platform.getPlatformByName("Reference")
        integrator = openmm.VerletIntegrator(0.001)
        self.context = openmm.Context(system, integrator, platform)

    def relax(self, sites: np.ndarray, phi: float, psi: float):
        """Energy in kJ/mol, and the geometry in nm."""
        for index, (atoms, goal) in enumerate(((PHI, phi), (PSI, psi))):
            self.turn.setTorsionParameters(index, *atoms, [np.radians(goal)])
        self.turn.updateParametersInContext(self.context)
        self.context.setPositions(sites)
        openmm.LocalEnergyMinimizer.minimize(self.context, 0.05, 2000)
        state = self.context.getState(getEnergy=True, getPositions=True, groups={0})
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        return energy, state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)


def column(phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Every ψ at one φ, turned there step by step in both directions."""
    bench = Bench()
    _, sites = bench.relax(bench.start, -80, 60)
    for angle in np.linspace(-80, phi, 2 + int(abs(phi + 80) // 10)):
        _, sites = bench.relax(sites, angle, 60)
    count = len(ANGLES)
    first = int(np.argmin(np.abs(ANGLES - 60)))
    energy, geometry = np.full(count, np.inf), np.zeros((count, *sites.shape))
    for way in (1, -1):
        moving = sites
        for step in range(count + 12):
            index = (first + way * step) % count
            found, moving = bench.relax(moving, phi, ANGLES[index])
            if found < energy[index]:
                energy[index], geometry[index] = found, moving
    return energy, geometry


def improve(job) -> tuple[float, np.ndarray]:
    """Relax one point again from the geometries of its neighbours."""
    phi, psi, energy, sites, others = job
    bench = Bench()
    for other in others:
        found, moved = bench.relax(other, phi, psi)
        if found < energy - 1e-3:
            energy, sites = found, moved
    return energy, sites


def scan(pool: ProcessPoolExecutor) -> tuple[np.ndarray, np.ndarray]:
    """V[φ, ψ] in kJ/mol above its lowest point, and the geometries in Å."""
    energy, geometry = map(np.array, zip(*pool.map(column, ANGLES), strict=True))
    count = len(ANGLES)
    fresh = np.ones_like(energy, bool)
    for _ in range(40):
        spots, jobs = [], []
        for i, j in itertools.product(range(count), repeat=2):
            near = [((i + 1) % count, j), (i - 1, j), (i, (j + 1) % count), (i, j - 1)]
            near = [spot for spot in near if fresh[spot]]
            if near:
                spots.append((i, j))
                others = [geometry[spot] for spot in near]
                jobs.append(
                    (ANGLES[i], ANGLES[j], energy[i, j], geometry[i, j], others)
                )
        fresh = np.zeros_like(fresh)
        for spot, (found, sites) in zip(
            spots, pool.map(improve, jobs, chunksize=16), strict=True
        ):
            fresh[spot] = found < energy[spot]
            energy[spot], geometry[spot] = found, sites
        print("improved", int(fresh.sum()), flush=True)
        if not fresh.any():
            break
    return energy - energy.min(), 10 * geometry


def shake(seed: int = 7) -> np.ndarray:
    """The atoms every 0,1 ps at 300 K, from the lowest minimum. In Å."""
    topology, sites = molecule()
    _, sites = Bench().relax(sites, -77.5, 54)
    integrator = openmm.LangevinMiddleIntegrator(KELVIN, 1.0, FS / 1000)
    integrator.setRandomNumberSeed(seed)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(force_field(topology, held=False), integrator, platform)
    context.setPositions(sites)
    context.setVelocitiesToTemperature(KELVIN, seed)
    shapes = []
    for _ in range(round(1000 * NS / KEEP)):
        integrator.step(round(1000 * KEEP / FS))
        now = context.getState(getPositions=True).getPositions(asNumpy=True)
        shapes.append(now.value_in_unit(unit.angstrom))
    return np.array(shapes, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        motion = pool.submit(shake)
        energy, sites = scan(pool)
        found = {"energy": energy, "sites": sites.astype(np.float32), "names": NAMES}
        np.savez_compressed(out / "scan.npz", **found)
        turns = np.stack([dihedral(motion.result(), about) for about in (PHI, PSI)], -1)
        np.savez_compressed(out / "motion.npz", turns=turns, every=KEEP)


if __name__ == "__main__":
    main()

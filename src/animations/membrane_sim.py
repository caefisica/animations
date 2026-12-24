"""TRAAK, a potassium channel of human neurons, in a lipid bilayer.

`python -m animations.membrane_sim` writes `media/membrane/membrane.npz`. The
protein is the crystal structure 4WFE, placed in the membrane by the OPM
database. The lipid is POPC, with one saturated tail and one unsaturated.
"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from animations.water import cuda_path

SOURCE = "https://opm-assets.storage.googleapis.com/pdb/4wfe.pdb"
OUT = Path("media/membrane")
FILES = ["amber14-all.xml", "amber14/tip3pfb.xml"]
KELVIN, SEED = 310, 5
MARGIN, SALT = 0.8, 0.15  # nm from the protein to the box, mol/L
STEP = 0.004  # ps
HOLD = 1000.0  # kJ/mol/nm² on the backbone, let go in stages
SETTLE, KEEP, FRAMES = 6_000, 10, 451  # ps before the film and between frames


def protein(path: Path):
    """The channel with its ions, its broken side chains and short gaps mended."""
    from openmm.unit import nanometer
    from pdbfixer import PDBFixer

    kept = [
        line
        for line in path.read_text().splitlines()
        if line.startswith(("ATOM", "TER", "SEQRES"))
        or (line.startswith("HETATM") and line[17:20].strip() == "K")
    ]
    clean = path.with_name("channel.pdb")
    clean.write_text("\n".join([*kept, "END"]))
    fixer = PDBFixer(str(clean))
    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    for chain, place in list(fixer.missingResidues):
        if place in (0, len(list(chains[chain].residues()))):
            del fixer.missingResidues[chain, place]
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=SEED)
    return fixer.topology, fixer.positions.in_units_of(nanometer)


def build(path: Path):
    """Topology, places and forces of the channel in lipid and salt water."""
    from openmm import app, unit

    field = app.ForceField(*FILES)
    model = app.Modeller(*protein(path))
    model.addHydrogens(field, pH=7.0)
    model.addMembrane(
        field,
        lipidType="POPC",
        minimumPadding=MARGIN * unit.nanometer,
        ionicStrength=SALT * unit.molar,
    )
    made = field.createSystem(
        model.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=3 * unit.amu,
    )
    return model.topology, model.positions, made


def shown(topology) -> dict:
    """Which atoms the film draws, and what they belong to."""
    kinds, molecules, names, index = [], [], [], []
    for atom in topology.atoms():
        residue = atom.residue
        water = residue.name in {"HOH", "CL", "NA", "Cl-", "Na+", "K"}
        if atom.element is None or atom.element.symbol == "H" or water:
            continue
        index.append(atom.index)
        kinds.append(residue.name == "POP" or residue.name == "POPC")
        molecules.append(residue.index)
        names.append(atom.name)
    return {
        "index": np.array(index),
        "lipid": np.array(kinds),
        "residue": np.array(molecules),
        "name": np.array(names),
    }


def run(path: Path, settle: float, frames: int) -> dict:
    import openmm as mm
    from openmm import app, unit

    topology, places, made = build(path)
    press = mm.MonteCarloMembraneBarostat(
        1.0,
        0.0,
        KELVIN,
        mm.MonteCarloMembraneBarostat.XYIsotropic,
        mm.MonteCarloMembraneBarostat.ZFree,
        25,
    )
    press.setRandomNumberSeed(SEED)
    made.addForce(press)

    spring = mm.CustomExternalForce("k*periodicdistance(x,y,z,x0,y0,z0)^2")
    spring.addGlobalParameter("k", HOLD / 2)
    for name in ("x0", "y0", "z0"):
        spring.addPerParticleParameter(name)
    bare = places.value_in_unit(unit.nanometer)
    for atom in topology.atoms():
        if atom.name in {"N", "CA", "C"} and atom.residue.name not in {"POP", "POPC"}:
            spring.addParticle(atom.index, list(bare[atom.index]))
    made.addForce(spring)

    mover = mm.LangevinMiddleIntegrator(KELVIN, 1.0, 0.001)
    mover.setRandomNumberSeed(SEED)
    work = app.Simulation(topology, made, mover)
    work.context.setPositions(places)
    work.minimizeEnergy(maxIterations=2000)
    work.context.setVelocitiesToTemperature(50, SEED)
    for warm in range(50, KELVIN + 1, 20):
        mover.setTemperature(warm)
        work.step(5000)
    mover.setTemperature(KELVIN)
    mover.setStepSize(STEP)
    for part in (1, 0.3, 0.1, 0.03, 0):
        work.context.setParameter("k", part * HOLD / 2)
        work.step(round(settle / 10 / STEP))
    work.step(round(settle / 2 / STEP))

    seen = shown(topology)
    kept, boxes = [], []
    for _ in range(frames):
        work.step(round(KEEP / STEP))
        # Molecules stay whole; the film puts them back in the box.
        state = work.context.getState(getPositions=True)
        at = state.getPositions(asNumpy=True)._value[seen["index"]]
        kept.append(np.rint(1000 * at).astype(np.int32))  # pm
        boxes.append(np.diag(state.getPeriodicBoxVectors(asNumpy=True)._value))
    return seen | {"places": np.array(kept), "boxes": np.array(boxes), "every": KEEP}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--settle", type=float, default=SETTLE, help="ps")
    parser.add_argument("--frames", type=int, default=FRAMES)
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    crystal = args.out / "4wfe.pdb"
    if not crystal.exists():
        urllib.request.urlretrieve(SOURCE, crystal)
    seen = run(crystal, args.settle, args.frames)
    np.savez_compressed(args.out / "membrane.npz", **seen)


if __name__ == "__main__":
    main()

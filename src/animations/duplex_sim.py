"""A hybrid of RNA and DNA and its DNA twin, in water with potassium chloride.

`python -m animations.duplex_sim --system hybrid` writes
`media/duplex/hybrid.npz`. The starts are the NMR structures 1RRD, for
r(GAAGAGAAGC)·d(GCTTCTCTTC), and 1AXP, for the same sequence in DNA. The force
field is OL3 for RNA and OL15 for DNA. `soft` is the hybrid with the charges of
its ions and phosphates scaled by 0.75, a mean way to count how the electrons
of water screen them. A run goes on from its last checkpoint.
"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from animations.water import cuda_path

SOURCE = "https://files.rcsb.org/download/{}.pdb"
STARTS = {"hybrid": "1RRD", "dna": "1AXP", "soft": "1RRD"}
OUT = Path("media/duplex")
FILES = [
    "amber14/DNA.OL15.xml",
    "amber14/RNA.OL3.xml",
    "amber14/tip3p.xml",
]
KELVIN, SEED = 300, 9
SIDE, SALT = 6.7, 0.15  # nm, mol/L
SCREEN = 0.75
PHOSPHATE = {"P", "OP1", "OP2", "O5'", "O3'"}
STEP, KEEP = 0.004, 100  # ps
PART = 100  # places in each file of the run: 10 ns
HOLD = 1000.0  # kJ/mol/nm² on the duplex, let go in stages


def build(path: Path):
    """Topology, places and forces of the first model in its box of water."""
    from openmm import Vec3, app, unit

    field = app.ForceField(*FILES)
    found = app.PDBFile(str(path))
    model = app.Modeller(found.topology, found.positions)
    model.delete([a for a in model.topology.atoms() if a.element.symbol == "H"])
    model.addHydrogens(field, pH=7.0)
    model.addSolvent(
        field,
        model="tip3p",
        boxSize=Vec3(SIDE, SIDE, SIDE) * unit.nanometer,
        positiveIon="K+",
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


def soften(made, topology) -> None:
    """Take a quarter off the net charge of every ion and phosphate."""
    import openmm as mm

    pairs = next(f for f in made.getForces() if isinstance(f, mm.NonbondedForce))
    shift = {}
    for residue in topology.residues():
        atoms = list(residue.atoms())
        if residue.name in {"K", "CL", "K+", "Cl-"}:
            charge = pairs.getParticleParameters(atoms[0].index)[0]._value
            shift[atoms[0].index] = (SCREEN - 1) * charge
        names = {atom.name: atom.index for atom in atoms}
        if "P" in names:
            before = next(
                atom.index
                for atom in topology.atoms()
                if atom.residue.index == residue.index - 1 and atom.name == "O3'"
            )
            group = [names[name] for name in PHOSPHATE - {"O3'"}] + [before]
            for one in group:
                shift[one] = shift.get(one, 0) + (1 - SCREEN) / len(group)

    old = {
        one: pairs.getParticleParameters(one)[0]._value
        for one in range(pairs.getNumParticles())
    }
    for one, more in shift.items():
        _, sigma, depth = pairs.getParticleParameters(one)
        pairs.setParticleParameters(one, old[one] + more, sigma, depth)
    for k in range(pairs.getNumExceptions()):
        i, j, product, sigma, depth = pairs.getExceptionParameters(k)
        if product._value and (i in shift or j in shift):
            grown = (old[i] + shift.get(i, 0)) * (old[j] + shift.get(j, 0))
            product = product * grown / (old[i] * old[j])
            pairs.setExceptionParameters(k, i, j, product, sigma, depth)


def shown(topology) -> dict:
    """The heavy atoms of the duplex and the ions, and what each one is."""
    rows = [
        (atom.index, atom.name, atom.residue.name, atom.residue.index)
        for atom in topology.atoms()
        if atom.residue.name != "HOH" and atom.element.symbol != "H"
    ]
    index, name, residue, step = zip(*rows, strict=True)
    return {
        "index": np.array(index),
        "name": np.array(name),
        "residue": np.array(residue),
        "step": np.array(step),
    }


def run(name: str, path: Path, out: Path, span: float) -> None:
    """Settle the box, then keep places until the run is `span` ns long."""
    import openmm as mm
    from openmm import app, unit

    topology, places, made = build(path)
    if name == "soft":
        soften(made, topology)
    seen = shown(topology)
    press = mm.MonteCarloBarostat(1.0, KELVIN, 25)
    press.setRandomNumberSeed(SEED)
    made.addForce(press)

    spring = mm.CustomExternalForce("k*periodicdistance(x,y,z,x0,y0,z0)^2")
    spring.addGlobalParameter("k", HOLD / 2)
    for axis in ("x0", "y0", "z0"):
        spring.addPerParticleParameter(axis)
    bare = places.value_in_unit(unit.nanometer)
    for one, residue in zip(seen["index"], seen["residue"], strict=True):
        if residue not in {"K", "CL"}:
            spring.addParticle(int(one), list(bare[one]))
    made.addForce(spring)

    mover = mm.LangevinMiddleIntegrator(KELVIN, 1.0, 0.001)
    mover.setRandomNumberSeed(SEED)
    work = app.Simulation(topology, made, mover)

    saved, parts = out / f"{name}.chk", out / f"{name}-parts"
    parts.mkdir(parents=True, exist_ok=True)
    if saved.exists():
        mover.setStepSize(STEP)
        work.loadCheckpoint(str(saved))
    else:
        work.context.setPositions(places)
        work.minimizeEnergy(maxIterations=2000)
        for warm in range(50, KELVIN + 1, 25):
            mover.setTemperature(warm)
            work.step(2000)
        mover.setStepSize(STEP)
        for part in (1, 0.3, 0.1, 0.03, 0):
            work.context.setParameter("k", part * HOLD / 2)
            work.step(round(200 / STEP))

    for part in range(round(1000 * span / KEEP / PART)):
        file = parts / f"{part:03d}.npz"
        if file.exists():
            continue
        kept, boxes = [], []
        for _ in range(PART):
            work.step(round(KEEP / STEP))
            state = work.context.getState(getPositions=True)
            at = state.getPositions(asNumpy=True)._value[seen["index"]]
            kept.append(np.rint(1000 * at).astype(np.int32))  # pm
            boxes.append(state.getPeriodicBoxVectors(asNumpy=True)._value[0, 0])
        np.savez_compressed(file, places=np.array(kept), boxes=np.array(boxes))
        work.saveCheckpoint(str(saved))
        print(name, part, flush=True)

    files = [np.load(file) for file in sorted(parts.glob("*.npz"))]
    np.savez_compressed(
        out / f"{name}.npz",
        **seen,
        places=np.concatenate([file["places"] for file in files]),
        boxes=np.concatenate([file["boxes"] for file in files]),
        every=KEEP,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=list(STARTS), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--span", type=float, default=1000, help="ns")
    args = parser.parse_args()
    cuda_path()
    args.out.mkdir(parents=True, exist_ok=True)
    entry = STARTS[args.system]
    path = args.out / f"{entry}.pdb"
    if not path.exists():
        urllib.request.urlretrieve(SOURCE.format(entry), path)
    run(args.system, path, args.out, args.span)


if __name__ == "__main__":
    main()

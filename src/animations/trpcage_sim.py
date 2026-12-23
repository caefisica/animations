"""Trp-cage at 300 K, and the same run after a jump to 500 K.

`python -m animations.trpcage_sim --pdb 1L2Y.pdb` writes
`media/trpcage/trpcage.npz`. The start is model 1 of the PDB entry 1L2Y, in
AMBER99SB-ILDN and TIP3P. The hot run keeps the volume of the cold one, so the
water stays liquid.
"""

import argparse
from pathlib import Path

import numpy as np

from animations.gromacs import advance, energies, gmx, path_of, settings

COLD, HOT = 300, 500  # K
JUMP, END = 4.0, 16.0  # ns
SETTLE = 0.2  # ns at each stage before the clock starts
MARGIN, SALT = 1.2, 0.15  # nm of water around the protein, and mol/L
STEP, FRAME = 0.002, 2.0  # ps
SEED = 7
COMMON = {
    "cutoff-scheme": "Verlet",
    "coulombtype": "PME",
    "rcoulomb": 1.0,
    "rvdw": 1.0,
    "DispCorr": "EnerPres",
    "constraints": "h-bonds",
}


def model(pdb: Path) -> str:
    """The atoms of the first model."""
    lines = pdb.read_text().splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("ENDMDL"))
    atoms = [line for line in lines[:end] if line.startswith("ATOM")]
    return "\n".join([*atoms, "END"]) + "\n"


def dynamics(length: float, kelvin: float, pressed: bool = False) -> dict:
    """Settings of a run of `length` ns, at 1 bar if `pressed`."""
    values = COMMON | {
        "integrator": "md",
        "dt": STEP,
        "nsteps": round(1000 * length / STEP),
        "nstxout-compressed": round(FRAME / STEP),
        "compressed-x-grps": "Protein",
        "nstenergy": round(FRAME / STEP),
        "nstlog": 500000,
        "tcoupl": "v-rescale",
        "tc-grps": "Protein Non-Protein",
        "tau-t": "0.1 0.1",
        "ref-t": f"{kelvin} {kelvin}",
    }
    if pressed:
        values |= {
            "pcoupl": "C-rescale",
            "tau-p": 2,
            "ref-p": 1,
            "compressibility": "4.5e-5",
        }
    return values


def build(folder: Path, pdb: Path) -> None:
    """The protein in salty water."""
    (folder / "model.pdb").write_text(model(pdb))
    gmx(
        folder,
        *("pdb2gmx", "-f", "model.pdb", "-o", "dry.gro", "-ignh"),
        *("-ff", "amber99sb-ildn", "-water", "tip3p"),
    )
    gmx(
        folder,
        *("editconf", "-f", "dry.gro", "-o", "box.gro", "-c"),
        *("-d", MARGIN, "-bt", "dodecahedron"),
    )
    gmx(folder, "solvate", *("-cp", "box.gro", "-o", "wet.gro", "-p", "topol.top"))
    settings(folder / "ions.mdp", **COMMON, integrator="steep")
    # The one warning is the net charge, which the ions below take away.
    ready = "grompp -f ions.mdp -c wet.gro -p topol.top -o ions.tpr -maxwarn 1"
    gmx(folder, *ready.split())
    gmx(
        folder,
        *("genion", "-s", "ions.tpr", "-o", "start.gro", "-p", "topol.top"),
        *("-pname", "NA", "-nname", "CL", "-neutral", "-conc", SALT, "-seed", SEED),
        answer="SOL\n",
    )


def simulate(folder: Path, pdb: Path, threads: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "start.gro").exists():
        build(folder, pdb)
    held = {"define": "-DPOSRES", "refcoord-scaling": "com"}
    fresh = {"gen-vel": "yes", "gen-temp": COLD, "gen-seed": SEED}
    settings(folder / "rest.mdp", **COMMON, integrator="steep", nsteps=2000)
    settings(folder / "warm.mdp", **(dynamics(SETTLE, COLD) | held | fresh))
    settings(folder / "settle.mdp", **(dynamics(SETTLE, COLD, True) | held))
    settings(folder / "first.mdp", **dynamics(JUMP, COLD))
    settings(folder / "cold.mdp", **dynamics(END - JUMP, COLD))
    settings(folder / "hot.mdp", **dynamics(END - JUMP, HOT))
    advance(folder, "rest", "start.gro", threads)
    advance(folder, "warm", "rest.gro", threads, "-r", "rest.gro")
    for name, before, *more in (
        ("settle", "warm", "-r", "rest.gro"),
        ("first", "settle"),
        ("cold", "first"),
        ("hot", "first"),
    ):
        advance(folder, name, f"{before}.gro", threads, "-t", f"{before}.cpt", *more)


def folds(folder: Path, name: str) -> np.ndarray:
    """A letter per residue and frame, by DSSP with the polyproline helix."""
    out = f"{name}.dat"
    gmx(folder, "dssp", "-f", f"{name}.xtc", "-s", f"{name}.tpr", "-o", out)
    rows = (folder / out).read_text().split()
    return np.array([list(row) for row in rows])


def joined(parts: dict[str, np.ndarray], name: str) -> np.ndarray:
    """The shared first run, and then one of the two that follow it."""
    return np.concatenate([parts["first"], parts[name][1:]])


def gather(folder: Path) -> dict[str, np.ndarray]:
    """Both runs of the protein, 16 ns each, and the names of its atoms."""
    runs = "first", "cold", "hot"
    paths = {name: path_of(folder, name, "Protein", "-pbc", "mol")[1] for name in runs}
    folded = {name: folds(folder, name) for name in runs}
    heat = {name: energies(folder, name, ("Temperature",))[:, 1] for name in runs}
    lines = (folder / "dry.gro").read_text().splitlines()[2:-1]
    return {
        "times": np.arange(round(1000 * END / FRAME) + 1) * FRAME / 1000,
        **{name: joined(paths, name) for name in ("cold", "hot")},
        **{f"{name}_folds": joined(folded, name) for name in ("cold", "hot")},
        **{f"{name}_heat": joined(heat, name) for name in ("cold", "hot")},
        "native": np.array(
            [[float(line[at : at + 8]) for at in (20, 28, 36)] for line in lines]
        ),
        "names": np.array([line[10:15].strip() for line in lines]),
        "residues": np.array([int(line[:5]) for line in lines]),
        "kinds": np.array([line[5:10].strip() for line in lines]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("media/trpcage"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    simulate(args.out / "run", args.pdb, args.threads)
    np.savez_compressed(args.out / "trpcage.npz", **gather(args.out / "run"))


if __name__ == "__main__":
    main()

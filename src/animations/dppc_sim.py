"""A bilayer of DPPC that freezes and melts, in Martini 3.

`python -m animations.dppc_sim --forcefield FOLDER` writes
`media/dppc/dppc.npz`. FOLDER holds `martini_v3.0.0.itp`,
`martini_v3.0.0_phospholipids_v1.itp` and `martini_v3.0.0_solvents_v1.itp`,
from github.com/marrink-lab/martini-forcefields. Souza et al., Nature Methods
18, 382 (2021).
"""

import argparse
from pathlib import Path

import numpy as np

from animations.gromacs import advance, energies, path_of, settings

SIDE = 11  # lipids along an edge of each layer
LIPIDS, WATERS = 2 * SIDE**2, 4332
BEADS = [
    *("NC3", "PO4", "GL1", "GL2"),
    *("C1A", "C2A", "C3A", "C4A"),
    *("C1B", "C2B", "C3B", "C4B"),
]
HEIGHTS = (2.25, 1.95, 1.65, 1.65, 1.3, 0.95, 0.6, 0.25, 1.3, 0.95, 0.6, 0.25)  # nm
ASIDE = (0, 0, 0, 0.35, 0, 0, 0, 0, 0.35, 0.35, 0.35, 0.35)  # nm
APART = 0.8  # nm between lipids at the start
HOT, COLD, RAMP = 330, 270, 250.0  # K, K, ns each way
SETTLE = 20.0  # ns at HOT
STEP, FRAME, ENERGY = 0.02, 100.0, 20.0  # ps
SEED = 5
FILES = (
    "martini_v3.0.0.itp",
    "martini_v3.0.0_phospholipids_v1.itp",
    "martini_v3.0.0_solvents_v1.itp",
)
COMMON = {
    "cutoff-scheme": "Verlet",
    "coulombtype": "reaction-field",
    "rcoulomb": 1.1,
    "epsilon-r": 15,
    "epsilon-rf": 0,
    "vdw-modifier": "Potential-shift-verlet",
    "rvdw": 1.1,
}


def lipids(tall: float) -> np.ndarray:
    """Beads of both layers, straight, on a square grid."""
    grid = APART * (np.stack(np.divmod(np.arange(SIDE**2), SIDE), 1) + 0.25)
    shape = np.stack([ASIDE, np.zeros(len(BEADS)), HEIGHTS], 1)
    up = shape + np.column_stack([grid, np.zeros(len(grid))])[:, None]
    down = up * [1, 1, -1]
    return np.concatenate([up, down]) + [0, 0, tall / 2]


def water(tall: float, rng) -> np.ndarray:
    """Beads on a grid in the two slabs outside the layers."""
    wide = SIDE * APART
    across = np.arange(0.25, wide - 0.2, 0.49)
    rows = np.arange(2.7, tall - 2.7, 0.49) + tall / 2
    spots = np.stack(np.meshgrid(across, across, rows, indexing="ij"), -1)
    spots = spots.reshape(-1, 3)
    chosen = rng.choice(len(spots), WATERS, replace=False)
    return spots[np.sort(chosen)] % [wide, wide, tall]


def write_start(folder: Path, forcefield: Path) -> None:
    """The first structure, the topology and the groups."""
    tall = 13.0
    rows = [
        (lipid + 1, "DPPC", bead, spot)
        for lipid, sites in enumerate(lipids(tall))
        for bead, spot in zip(BEADS, sites, strict=True)
    ]
    wet = water(tall, np.random.default_rng(SEED))
    rows += [(LIPIDS + i + 1, "W", "W", spot) for i, spot in enumerate(wet)]
    lines = ["DPPC", str(len(rows))]
    for index, (residue, name, bead, spot) in enumerate(rows, 1):
        place = "".join(f"{value:8.3f}" for value in spot)
        lines.append(f"{residue:5d}{name:<5}{bead:>5}{index:5d}{place}")
    wide = SIDE * APART
    lines.append(f"{wide:10.5f}{wide:10.5f}{tall:10.5f}")
    (folder / "start.gro").write_text("\n".join(lines) + "\n")
    includes = [f'#include "{(forcefield / name).resolve()}"' for name in FILES]
    top = [*includes, "[ system ]", "DPPC", "[ molecules ]"]
    top += [f"DPPC {LIPIDS}", f"W {WATERS}"]
    (folder / "topol.top").write_text("\n".join(top) + "\n")


def dynamics(length: float, step: float = STEP) -> dict:
    """Settings of a run of `length` ns at no tension and 1 bar.

    One bath for all the beads: with two, C-rescale refuses to change them.
    """
    return COMMON | {
        "integrator": "md",
        "dt": step,
        "nsteps": round(1000 * length / step),
        "nstxout-compressed": round(FRAME / step),
        "nstenergy": round(ENERGY / step),
        "nstcalcenergy": 20,
        "nstlog": 500000,
        "tcoupl": "v-rescale",
        "tc-grps": "System",
        "tau-t": 1,
        "ref-t": HOT,
        "pcoupl": "C-rescale",
        "pcoupltype": "semiisotropic",
        "tau-p": 4,
        "ref-p": "1 1",
        "compressibility": "3e-4 3e-4",
    }


def ramp(length: float) -> dict:
    """Cool and heat back, `length` ns each way."""
    return dynamics(2 * length) | {
        "annealing": "single",
        "annealing-npoints": 3,
        "annealing-time": f"0 {1000 * length:g} {2000 * length:g}",
        "annealing-temp": f"{HOT} {COLD} {HOT}",
    }


def simulate(folder: Path, forcefield: Path, length: float, threads: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_start(folder, forcefield)
    fresh = {"gen-vel": "yes", "gen-temp": HOT, "gen-seed": SEED}
    settings(folder / "rest.mdp", **COMMON, integrator="steep", nsteps=3000)
    settings(folder / "soft.mdp", **(dynamics(0.5, 0.005) | fresh))
    settings(folder / "settle.mdp", **dynamics(SETTLE))
    settings(folder / "ramp.mdp", **ramp(length))
    for name, start in (
        ("rest", "start.gro"),
        ("soft", "rest.gro"),
        ("settle", "soft.gro"),
    ):
        advance(folder, name, start, threads)
    advance(folder, "ramp", "settle.gro", threads, "-t", "settle.cpt")


def gather(folder: Path) -> dict[str, np.ndarray]:
    """Beads of the lipids, the box, and the enthalpy with its temperature."""
    times, sites, boxes = path_of(folder, "ramp", "DPPC", "-pbc", "mol")
    terms = ("Temperature", "Enthalpy", "Box-X", "Box-Y")
    return {
        "times": times / 1000,
        "lipids": sites.reshape(len(times), LIPIDS, len(BEADS), 3),
        "boxes": np.diagonal(boxes, axis1=1, axis2=2),
        "energy": energies(folder, "ramp", terms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcefield", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("media/dppc"))
    parser.add_argument("--length", type=float, default=RAMP, help="ns each way")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    simulate(args.out / "run", args.forcefield, args.length, args.threads)
    np.savez_compressed(args.out / "dppc.npz", **gather(args.out / "run"))


if __name__ == "__main__":
    main()

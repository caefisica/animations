"""Runs of GROMACS and what they leave on disk.

`gmx` has to be in the PATH, or its full path in GMX.
"""

import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

HEADER = 84  # bytes before the box in a TRR frame of single precision
HEAD = np.dtype(">i4")


def gmx(folder: Path, *words, answer: str = "") -> None:
    """One command in `folder`. The end of its log goes in the error."""
    command = [os.environ.get("GMX", "gmx"), "-nobackup", *map(str, words)]
    done = subprocess.run(
        command, cwd=folder, input=answer, text=True, capture_output=True, check=False
    )
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)}\n{done.stderr[-3000:]}")


def settings(path: Path, **values) -> None:
    """An MDP file. Dashes are written as underscores."""
    path.write_text("".join(f"{key} = {value}\n" for key, value in values.items()))


def advance(folder: Path, name: str, start: str, threads: int, *more) -> None:
    """Build `name.tpr` from `name.mdp` and `start`, then run it.

    A run that was cut goes on from its last checkpoint.
    """
    if (folder / f"{name}.gro").exists():
        return
    if not (folder / f"{name}.cpt").exists():
        gmx(
            folder,
            *("grompp", "-f", f"{name}.mdp", "-c", start, "-p", "topol.top"),
            *("-o", f"{name}.tpr", "-po", f"{name}.out.mdp", *more),
        )
    gmx(
        folder,
        *("mdrun", "-deffnm", name, "-cpi", f"{name}.cpt"),
        *("-ntmpi", 1, "-ntomp", threads, "-pin", "off"),
    )


def path_of(
    folder: Path, name: str, group: str, *more
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times in ps, positions in nm and box sides of one group of atoms."""
    whole = folder / f"{name}.trr"
    gmx(
        folder,
        *("trjconv", "-f", f"{name}.xtc", "-s", f"{name}.tpr", "-o", whole.name, *more),
        answer=f"{group}\n",
    )
    raw = whole.read_bytes()
    count = int(np.frombuffer(raw, HEAD, 1, 64)[0])
    frame = np.dtype(
        [
            ("sizes", ">i4", 19),
            ("time", ">f4"),
            ("lambda", ">f4"),
            ("box", ">f4", (3, 3)),
            ("sites", ">f4", (count, 3)),
        ]
    )
    frames = np.frombuffer(raw, frame)
    whole.unlink()
    return (
        frames["time"].astype(float),
        frames["sites"].astype(np.float32),
        frames["box"].astype(np.float32),
    )


def energies(folder: Path, name: str, terms: Sequence[str]) -> np.ndarray:
    """A row per saved step: the time in ps, then each term."""
    out = folder / f"{name}.xvg"
    gmx(
        folder,
        *("energy", "-f", f"{name}.edr", "-o", out.name),
        answer="\n".join(terms) + "\n\n",
    )
    # GROMACS writes the terms in its own order, whatever the order asked for.
    heads = re.findall(r'^@ s\d+ legend "(.*)"$', out.read_text(), re.MULTILINE)
    table = np.loadtxt(out, comments=("#", "@"))
    return table[:, [0, *(1 + heads.index(term) for term in terms)]]

"""Fetch and reduce the published bands of graphene on boron carbides.

`python -m animations.graphene_data [--runs DIR]` reads the VASP runs of
Nanomaterials 14, 1659 (2024), which their authors share under the MIT licence,
and writes `media/graphene/graphene.npz`. It fetches about 190 MB the first time.
"""

import argparse
import urllib.request
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

SOURCE = (
    "https://raw.githubusercontent.com/Photonico/Graphene-BC_20230622/"
    "e2ec90e45fede34f9f47e2ebeb446b09715fdb8b/3_Bandstructure"
)
SYSTEMS = {
    "graphene": "D_Graphene",
    "bc3": "E_Graphene-BC3_hollow",
    "borophene": "F_Graphene-Borophene_top",
    "b4c3": "G_Graphene-B4C3_top",
}
FUNCTIONALS = "PBE", "HSE"
OUT = Path("media/graphene/graphene.npz")
CORNER = np.array([1 / 3, 1 / 3, 0])  # K, in the basis of the reciprocal lattice
WINDOW = 0.02  # 1/Å, where the bands are still a cone


def fetch(name: str, folder: Path) -> Path:
    path = folder / f"{name}.vasprun.xml"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{SOURCE}/{name}/vasprun.xml", part)
        part.rename(path)
    return path


def numbers(node) -> np.ndarray:
    return np.array([[float(word) for word in row.text.split()] for row in node])


def read(path: Path) -> dict[str, np.ndarray]:
    """The path in k, its distance to K, the bands in eV and the crystal."""
    root = ElementTree.parse(path).getroot()
    # A hybrid run keeps the path apart from the mesh it converged on.
    extra = next(root.iter("eigenvalues_kpoints_opt"), None)
    where = root if extra is None else extra
    bands = root.find("calculation") if extra is None else extra
    points = numbers(where.find(".//varray[@name='kpointlist']"))
    levels = [numbers(k)[:, 0] for k in bands.find(".//eigenvalues/array/set/set")]
    last = root.findall("structure")[-1]
    cell = numbers(last.find("crystal/varray[@name='basis']"))
    places = numbers(last.find("varray[@name='positions']")) % 1
    inverse = 2 * np.pi * np.linalg.inv(cell).T
    steps = np.linalg.norm(np.diff(points, axis=0) @ inverse, axis=1)
    electrons = float(root.find(".//i[@name='NELECT']").text)
    names = [
        row.find("c").text.strip()
        for row in root.findall(".//array[@name='atoms']/set/rc")
    ]
    return {
        "path": np.concatenate([[0], np.cumsum(steps)]),
        "away": np.linalg.norm((points - CORNER) @ inverse, axis=1),
        "bands": np.array(levels),
        "filled": np.array(round(electrons / 2)),
        "cell": cell,
        "sites": places @ cell,
        "boron": np.array(names) == "B",
    }


def gaps(run: dict[str, np.ndarray]) -> np.ndarray:
    """Between the last filled band and the next one, in meV."""
    filled = int(run["filled"])
    return 1e3 * (run["bands"][:, filled] - run["bands"][:, filled - 1])


def cone(away: np.ndarray, gap: np.ndarray) -> tuple[float, float, float]:
    """Fit g² = Δ² + (2ħv)² δk² near K: the signed Δ², 2ħv in meV Å, and R²."""
    near = away < WINDOW
    x, y = away[near] ** 2, gap[near] ** 2
    slope, square = np.polyfit(x, y, 1)
    left = y - square - slope * x
    return square, slope**0.5, 1 - (left**2).sum() / ((y - y.mean()) ** 2).sum()


def corrected(measured: float, artefact: float) -> float:
    """The gap at K, from the one measured a little away from it."""
    return max(measured**2 - artefact**2, 0) ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUT.parent / "runs")
    folder = parser.parse_args().runs
    found = {}
    for system, name in SYSTEMS.items():
        for functional in FUNCTIONALS:
            run = read(fetch(f"{name}_{functional}", folder))
            tag = f"{system}_{functional.lower()}"
            found |= {f"{tag}_{key}": value for key, value in run.items()}
            measured, nearest = gaps(run), run["away"].argmin()
            square, slope, r2 = cone(run["away"], measured)
            artefact = slope * run["away"][nearest]
            print(
                f"{tag}: g = {measured[nearest]:.1f} meV at {run['away'][nearest]:.5f} 1/Å, "
                f"artefact {artefact:.1f}, corrected "
                f"{corrected(measured[nearest], artefact):.1f}, "
                f"fit {np.sign(square) * abs(square) ** 0.5:.1f}, R² = {r2:.4f}"
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **found)


if __name__ == "__main__":
    main()

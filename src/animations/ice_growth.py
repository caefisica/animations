"""Count the ice in each run of `ice_sim`, and keep what the page shows.

`python -m animations.ice_growth` reads `media/ice/ice-K.npz` and writes
`media/ice/growth-K.npz`: ice molecules against time, front speeds, and the
positions and structure of every molecule in the frames of the film.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from animations.ice_order import CUBIC, classify

FOLDER = Path("media/ice")
SHOWN = 250  # K, the run that fills the middle of the film
RUNS = (260, 250, 240, 230)  # K, in the order of the last scene
LONG, SHORT = 301, 73  # pictures of the long run and of each short one
SPACING = 0.04  # ns between saved frames
MOLECULES = 4800
DENSITY = 30.4  # molecules in 1 nm³ of ice, from the crystal we build
FROZEN = 0.9  # share of ice where the two fronts start to meet


def settle(sites: np.ndarray, boxes: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Shift of each frame that holds the crystal still."""
    shift = np.zeros((len(sites), 3))
    for i in range(1, len(sites)):
        solid = (kinds[i] >= CUBIC) & (kinds[i - 1] >= CUBIC)
        step = sites[i][solid] / boxes[i] - sites[i - 1][solid] / boxes[i - 1]
        shift[i] = shift[i - 1] - np.median(step - np.round(step), axis=0)
    return shift


def speed(ice: np.ndarray, area: float, density: float) -> float:
    """Speed of one front in Å/ns: a line fitted until the fronts are near."""
    met = np.flatnonzero(ice >= FROZEN * MOLECULES)
    stop = met[0] if len(met) else len(ice)
    rate = np.polyfit(SPACING * np.arange(stop), ice[:stop], 1)[0]
    return 10 * rate / (2 * density * area)


def pictures(count: int, saved: int) -> np.ndarray:
    return np.rint(np.linspace(0, saved - 1, count)).astype(int)


def read(run: Path, kelvin: int) -> dict[str, np.ndarray]:
    with np.load(run) as data:
        paths, boxes = data["paths"], data["boxes"]
    oxygens = paths[:, :, 0].astype(float)
    with ProcessPoolExecutor() as pool:
        kinds = np.array(list(pool.map(classify, oxygens, boxes, chunksize=8)))
    shift = settle(oxygens, boxes, kinds)
    kept = {
        "ice": (kinds >= CUBIC).sum(1),
        "cubic": (kinds == CUBIC).sum(1),
        "boxes": boxes,
    }
    if kelvin == SHOWN:
        kept |= {"kinds": kinds.astype(np.int8), "shift": shift}
    counts = (SHORT, LONG) if kelvin == SHOWN else (SHORT,)
    for count in counts:
        at = pictures(count, len(paths))
        bodies = paths[at] / boxes[at][:, None, None] + shift[at][:, None, None]
        bodies -= np.floor(bodies[:, :, :1])
        kept[f"bodies{count}"] = (bodies * boxes[at][:, None, None]).astype(np.float32)
        kept[f"kinds{count}"] = kinds[at].astype(np.int8)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, nargs="*", default=RUNS)
    args = parser.parse_args()
    for kelvin in args.runs:
        kept = read(FOLDER / f"ice-{kelvin}.npz", kelvin)
        area = float(np.prod(kept["boxes"][0][:2]))
        pace = speed(kept["ice"], area, DENSITY)
        np.savez(FOLDER / f"growth-{kelvin}.npz", speed=pace, **kept)
        print(f"{kelvin} K: {kept['ice'][0]} to {kept['ice'][-1]}, {pace:.2f} Å/ns")


if __name__ == "__main__":
    main()

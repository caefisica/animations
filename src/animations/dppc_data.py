"""What the bilayer shows as it cools and heats: its area and its heat."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from animations.dppc_sim import COLD, HOT, LIPIDS

DATA = Path("media/dppc/dppc.npz")
SHOTS = {"warm": 300, "gel": 174, "fluid": 174}  # frames of each film
WHOLE = 121  # frames of `warm` that fill the width of the page
EDGE = 4  # K left out at each end of the heat capacity
ROOM = 1.1  # times wider that `gel` and `fluid` are, for the fluid to fit
REACH = 6.0  # K on each side of the line whose slope it is


@dataclass(frozen=True)
class Way:
    """One ramp. Arrays run from cold to hot, a value per kelvin."""

    kelvin: np.ndarray
    area: np.ndarray  # nm² per lipid
    heat_kelvin: np.ndarray
    heat: np.ndarray  # kJ/mol/K per mole of lipid

    @property
    def peak(self) -> float:
        """The temperature where most heat goes in."""
        return self.heat_kelvin[self.heat.argmax()]


def aimed(times: np.ndarray, length: float) -> np.ndarray:
    """Temperature the bath asks for at each time, in ns."""
    return np.interp(times, [0, length, 2 * length], [HOT, COLD, HOT])


def binned(kelvin: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the values within half a kelvin of each whole one."""
    degrees = np.arange(COLD, HOT + 1)
    near = np.rint(kelvin).astype(int)
    return degrees, np.array([values[near == degree].mean() for degree in degrees])


def slopes(kelvin: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope of the line through the values within REACH of each kelvin."""
    degrees = np.arange(COLD + EDGE, HOT - EDGE + 1)
    near = [np.abs(kelvin - degree) <= REACH for degree in degrees]
    return degrees, np.array(
        [
            np.polyfit(kelvin[one] - at, values[one], 1)[0]
            for at, one in zip(degrees, near, strict=True)
        ]
    )


def way(kelvin: np.ndarray, area: np.ndarray, enthalpy: np.ndarray) -> Way:
    return Way(*binned(kelvin, area), *slopes(kelvin, enthalpy / LIPIDS))


@lru_cache(maxsize=1)
def ways() -> tuple[Way, Way]:
    """The cooling and then the heating."""
    with np.load(DATA) as data:
        time, _, enthalpy, wide, deep = data["energy"].T
    time, length = time / 1000, time[-1] / 2000
    kelvin, area = aimed(time, length), wide * deep / (LIPIDS / 2)
    cooling = time <= length
    return tuple(
        way(kelvin[part], area[part], enthalpy[part]) for part in (cooling, ~cooling)
    )

"""Free quantum packets in closed form, in units where hbar = m = 1."""

import numpy as np

AI_0, SLOPE_0 = 0.3550280538878172, -0.2588194037928068  # Ai and Ai' at zero
SERIES = 6.0  # beyond it the asymptotic forms are better than the power series
TERMS = 9


def spread(time: np.ndarray | float) -> np.ndarray | float:
    """Width over the initial width, with the time in units of tau = 2 width^2."""
    return np.sqrt(1 + np.square(time))


def gaussian(x: np.ndarray, width: float, k: float, time: float) -> np.ndarray:
    """A packet that starts centred on zero with its peak at one. Time in units of tau."""
    growth = 1 + 1j * time
    centre = 2 * k * width**2 * time
    phase = k * x - (k * width) ** 2 * time
    return np.exp(-((x - centre) ** 2) / (4 * width**2 * growth) + 1j * phase) / (
        np.sqrt(growth)
    )


def comoving(x: np.ndarray, width: float, k: float, time: float) -> np.ndarray:
    """The same packet seen from its centre."""
    return gaussian(x + 2 * k * width**2 * time, width, k, time)


def superposition(x: np.ndarray, waves: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Plane waves in phase at zero, scaled so that the crest there is one."""
    return weights @ np.exp(1j * np.outer(waves, x)) / weights.sum()


def airy(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    value = np.empty_like(z)
    near = np.abs(z) <= SERIES
    value[near] = _series(z[near])
    value[z > SERIES] = _decay(z[z > SERIES])
    value[z < -SERIES] = _waves(-z[z < -SERIES])
    return value


def airy_front(time: np.ndarray | float) -> np.ndarray | float:
    """How far the Airy packet has moved, for B = 1."""
    return np.square(time) / 4


def airy_packet(x: np.ndarray, time: float) -> np.ndarray:
    """The packet of Berry and Balazs, for B = 1."""
    phase = time / 2 * (x - time**2 / 6)
    return airy(x - airy_front(time)) * np.exp(1j * phase)


def _series(z: np.ndarray) -> np.ndarray:
    even, odd = np.ones_like(z), z.copy()
    total = AI_0 * even + SLOPE_0 * odd
    for n in range(3, 120, 3):
        even = even * z**3 / (n * (n - 1))
        odd = odd * z**3 / (n * (n + 1))
        total += AI_0 * even + SLOPE_0 * odd
    return total


def _coefficients() -> np.ndarray:
    u = [1.0]
    for n in range(1, TERMS):
        u.append(
            u[-1] * (6 * n - 5) * (6 * n - 3) * (6 * n - 1) / (216 * n * (2 * n - 1))
        )
    return np.array(u)


def _decay(z: np.ndarray) -> np.ndarray:
    zeta = 2 / 3 * z**1.5
    powers = (-1 / zeta) ** np.arange(TERMS)[:, None]
    return np.exp(-zeta) * (_coefficients() @ powers) / (2 * np.sqrt(np.pi) * z**0.25)


def _waves(z: np.ndarray) -> np.ndarray:
    zeta = 2 / 3 * z**1.5
    terms = _coefficients() @ (1j / zeta) ** np.arange(TERMS)[:, None]
    wave = np.exp(-1j * (zeta - np.pi / 4)) * terms
    return wave.real / (np.sqrt(np.pi) * z**0.25)

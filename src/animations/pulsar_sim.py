"""Gravitational waves of the Hulse-Taylor binary, as the height field r*h+ on
the orbital plane.

Units: the orbital period is 1 and distances are in wavelengths, lambda = c P.
In the orbital plane e1 is the polar axis and e2 is the azimuth, so
r*h+ is proportional to the second time derivative of Q_zz - Q_phiphi,
taken at the retarded time t - r/c = t - rho.
"""

import numpy as np

M1, M2 = 1.438, 1.390  # solar masses
PERIOD_HOURS = 7.75
ECCENTRICITY = 0.617
LAMBDA_AU = 55.9  # c P in astronomical units
HALF_SIDE = 3.0  # the grid reaches this many wavelengths along x and y
HOLE = 0.8  # the field is cut out inside this radius

_C = 299792458.0
_AU = 1.495978707e11


def wavelength_au() -> float:
    return _C * PERIOD_HOURS * 3600 / _AU


def _kepler(mean_anomaly: np.ndarray) -> np.ndarray:
    e = ECCENTRICITY
    anomaly = mean_anomaly.copy()
    for _ in range(40):
        anomaly -= (anomaly - e * np.sin(anomaly) - mean_anomaly) / (1 - e * np.cos(anomaly))
    return anomaly


def strain(rho: np.ndarray, phi: np.ndarray, t: float) -> np.ndarray:
    """r*h+ (arbitrary scale) at distance rho, azimuth phi, time t in periods."""
    e = ECCENTRICITY
    mean = 2 * np.pi * ((t - rho) % 1.0)
    anomaly = _kepler(mean)
    x = np.cos(anomaly) - e
    y = np.sqrt(1 - e**2) * np.sin(anomaly)
    r = 1 - e * np.cos(anomaly)
    rate = 2 * np.pi / r
    vx = -np.sin(anomaly) * rate
    vy = np.sqrt(1 - e**2) * np.cos(anomaly) * rate
    gm = 4 * np.pi**2
    ax, ay = -gm * x / r**3, -gm * y / r**3
    px, py = -np.sin(phi), np.cos(phi)
    along_v = vx * px + vy * py
    along_a = ax * px + ay * py
    along_x = x * px + y * py
    return -2 * (along_v**2 + along_a * along_x)


def height_field(size: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid x, y (in wavelengths) and the compressed field on it."""
    axis = np.linspace(-HALF_SIDE, HALF_SIDE, size)
    x, y = np.meshgrid(axis, axis)
    rho = np.hypot(x, y)
    field = strain(np.maximum(rho, 1e-3), np.arctan2(y, x), t)
    scale = np.percentile(np.abs(field[np.hypot(x, y) > HOLE]), 75) * 2
    return x, y, np.tanh(field / scale)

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
HALF_SIDE = 3.0  # the grid reaches this many wavelengths along x and y
# The far-field formula does not hold near the binary, so the field grows from
# zero to its full size between these radii.
NEAR = (0.6, 0.8)
PEAK = 180.0  # strain, in the units of `strain`, where the drawn height is cut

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
    """Grid x, y (in wavelengths) and the field on it, from -1 to 1."""
    axis = np.linspace(-HALF_SIDE, HALF_SIDE, size)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    rho = np.hypot(x, y)
    start, full = NEAR
    ease = np.clip((rho - start) / (full - start), 0, 1)
    field = np.clip(strain(rho, np.arctan2(y, x), t) / PEAK, -1, 1)
    return x, y, field * ease**2 * (3 - 2 * ease)

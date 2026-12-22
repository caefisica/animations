"""Tell ice from liquid water, molecule by molecule, with CHILL+.

Nguyen and Molinero, J. Phys. Chem. B 119, 9369 (2015). Each oxygen gets a
vector of third-order spherical harmonics over its four nearest neighbours.
The correlation of two such vectors tells whether the bond between them is
staggered or eclipsed, and the count of each kind names the structure.
"""

import numpy as np

LIQUID, EDGE, CUBIC, HEXAGONAL = range(4)
NEIGHBOURS = 4
REACH = 0.35  # nm, the first shell


def nearest(sites: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four nearest neighbours of each site, and the vectors to them."""
    names = np.empty((len(sites), NEIGHBOURS), int)
    for start in range(0, len(sites), 512):
        gaps = sites[None] - sites[start : start + 512, None]
        gaps -= box * np.round(gaps / box)
        far = (gaps**2).sum(-1)
        far[np.arange(len(far)), start + np.arange(len(far))] = np.inf
        names[start : start + 512] = np.argpartition(far, NEIGHBOURS)[:, :NEIGHBOURS]
    reach = sites[names] - sites[:, None]
    return names, reach - box * np.round(reach / box)


def harmonics(reach: np.ndarray) -> np.ndarray:
    """Real spherical harmonics of order 3, summed over the neighbours."""
    x, y, z = np.moveaxis(reach / np.linalg.norm(reach, axis=-1, keepdims=True), -1, 0)
    parts = (
        z * (5 * z**2 - 3) / 2,
        np.sqrt(3 / 8) * x * (5 * z**2 - 1),
        np.sqrt(3 / 8) * y * (5 * z**2 - 1),
        np.sqrt(15) / 2 * z * (x**2 - y**2),
        np.sqrt(15) * x * y * z,
        np.sqrt(5 / 8) * x * (x**2 - 3 * y**2),
        np.sqrt(5 / 8) * y * (3 * x**2 - y**2),
    )
    return np.stack([part.sum(1) for part in parts], axis=-1)


def classify(sites: np.ndarray, box: np.ndarray) -> np.ndarray:
    names, reach = nearest(sites, box)
    order = harmonics(reach)
    order /= np.linalg.norm(order, axis=1, keepdims=True)
    bonds = (order[:, None] * order[names]).sum(-1)
    near = np.linalg.norm(reach, axis=-1) < REACH
    staggered = ((bonds <= -0.8) & near).sum(1)
    eclipsed = ((bonds >= -0.35) & (bonds <= 0.25) & near).sum(1)
    kind = np.full(len(sites), LIQUID)
    # A molecule beside the crystal: some staggered bonds and a neighbour in ice.
    beside = ((staggered[names] > 2) & near).any(1)
    kind[(staggered == 2) & beside] = EDGE
    kind[
        (staggered == 3) & (eclipsed == 0) & ((staggered[names] > 1) & near).any(1)
    ] = EDGE
    kind[(staggered == 3) & (eclipsed == 1)] = HEXAGONAL
    kind[staggered == 4] = CUBIC
    return kind

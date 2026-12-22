"""Diffusion-limited aggregation on a square lattice, one walker at a time.

Far from the aggregate a walker jumps to a random point of the largest empty
circle around it, which is where its walk would first leave that circle. Near
the aggregate it takes lattice steps. It sticks beside the first occupied site.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REACH = 40  # sites around each particle where the distance map is exact
NEAR = 3  # below this distance a walker moves one site at a time
MOVES = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
CIRCLE = 200  # launch circle of the runs with a finite life
LIVES = 0, 5, 20, 40
SEEDS = 8


@dataclass(frozen=True)
class Walk:
    """The aggregate before the walk, the launch radius, and every step of it."""

    sites: np.ndarray
    circle: float
    path: np.ndarray


class Cluster:
    """The occupied sites, in order of arrival, with the seed at the origin."""

    def __init__(self, half: int):
        self.half = half
        self.gap = np.full((2 * half + 1, 2 * half + 1), float(REACH))
        grid = np.arange(-REACH, REACH + 1)
        self.stamp = np.hypot(grid[:, None], grid)
        self.sites: list[tuple[int, int]] = []
        self.radius = 0.0
        self.add(0, 0)

    def add(self, x: int, y: int) -> None:
        if max(abs(x), abs(y)) + REACH > self.half:
            raise ValueError(f"the aggregate reached the edge of the map at {(x, y)}")
        i, j = x + self.half, y + self.half
        around = np.s_[i - REACH : i + REACH + 1, j - REACH : j + REACH + 1]
        np.minimum(self.gap[around], self.stamp, out=self.gap[around])
        self.sites.append((x, y))
        self.radius = max(self.radius, float(np.hypot(x, y)))

    def distance(self, x: int, y: int) -> float:
        """A distance that no occupied site is closer than."""
        outside = float(np.hypot(x, y)) - self.radius
        if max(abs(x), abs(y)) > self.half:
            return outside
        return max(float(self.gap[x + self.half, y + self.half]), outside)


def survival(distance: float, death: float) -> float:
    """Chance to leave a circle alive, with a chance `death` of vanishing per step."""
    return float(1 / np.i0(2 * distance * np.sqrt(death)))


def walk(
    cluster: Cluster, circle: float, death: float, rng: np.random.Generator
) -> tuple[int, int] | None:
    """Where one walker from the launch circle sticks, or None if it never arrives."""
    angle = rng.uniform(0, 2 * np.pi)
    x, y = round(circle * np.cos(angle)), round(circle * np.sin(angle))
    # A walker that vanishes on its first jump leaves no trace, so it is not drawn.
    first = True
    while (gap := cluster.distance(x, y)) != 1:
        if gap == 0 or np.hypot(x, y) > 20 * circle:
            return None
        if gap < NEAR:
            alive = 1 - death
            dx, dy = MOVES[rng.integers(4)]
        else:
            jump = gap - 1
            alive = survival(jump, death) if death else 1
            angle = rng.uniform(0, 2 * np.pi)
            dx, dy = round(jump * np.cos(angle)), round(jump * np.sin(angle))
        if death and not first and rng.random() > alive:
            return None
        first = False
        x, y = x + int(dx), y + int(dy)
    return x, y


def grow(
    count: int, seed: int, circle: float | None = None, life: float = 0
) -> np.ndarray:
    """`count` sites in order of arrival.

    Without `circle` the launch circle stays just outside the aggregate. `life`
    is λ: a walker vanishes at each step with a chance λ / circle². Growth ends
    early when a branch touches a fixed launch circle.
    """
    rng = np.random.default_rng(seed)
    half = round(1.5 * circle) if circle else round(3 * count**0.6) + 2 * REACH
    cluster = Cluster(half)
    while len(cluster.sites) < count and cluster.radius < (circle or np.inf) - 1:
        launch = circle or cluster.radius + 5
        site = walk(cluster, launch, life / launch**2, rng)
        if site:
            cluster.add(*site)
    return np.array(cluster.sites)


def within(sites: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """How many particles lie inside each radius around the seed."""
    return np.searchsorted(np.sort(np.hypot(*sites.T)), radii, side="right")


def dimension(sites: np.ndarray, start: float, stop: float) -> tuple[float, float]:
    """Slope and intercept of log N against log r between two radii."""
    radii = np.geomspace(start, stop, 30)
    return tuple(np.polyfit(np.log10(radii), np.log10(within(sites, radii)), 1))


def trace(count: int, circle: float, steps: tuple[int, int], seed: int) -> Walk:
    """A plain lattice walk that starts at the lower left and sticks within `steps`."""
    sites = grow(count, seed)
    touching = {
        (int(x + dx), int(y + dy)) for x, y in sites for dx, dy in MOVES
    }  # includes occupied sites, which a walk meets only after a touching one
    rng = np.random.default_rng(seed)
    while True:
        angle = rng.uniform(1.15, 1.35) * np.pi
        start = np.rint(circle * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        moves = MOVES[rng.integers(4, size=steps[1])]
        path = np.vstack([start, start + np.cumsum(moves, axis=0)])
        hit = next(
            (i for i, at in enumerate(path.tolist()) if tuple(at) in touching), 0
        )
        inside = np.abs(path[: hit + 1]).max() < 1.3 * circle
        if hit >= steps[0] and inside:
            return Walk(sites, circle, path[: hit + 1])


def simulate(pool) -> dict[str, np.ndarray]:
    """Every run the film shows."""
    big = pool.submit(grow, 12000, 114)
    short = pool.submit(trace, 500, 46, (900, 1300), 3)
    runs = {
        f"life_{life}_{seed}": pool.submit(grow, 5000, 10 + seed, CIRCLE, life)
        for life in LIVES
        for seed in range(SEEDS)
    }
    step = short.result()
    return {
        "sites": big.result(),
        "walk_sites": step.sites,
        "walk_path": step.path,
        "walk_circle": np.array(step.circle),
        **{name: run.result() for name, run in runs.items()},
    }


def load(path: Path) -> dict[str, np.ndarray]:
    """The runs, computed once and kept in `path`."""
    if not path.exists():
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor() as pool:
            np.savez_compressed(path, **simulate(pool))
    with np.load(path) as data:
        return dict(data)


if __name__ == "__main__":
    media = Path("media")
    media.mkdir(exist_ok=True)
    load(media / "dla.npz")

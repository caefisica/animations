"""Teach networks the energy of alanine dipeptide from the shapes it visits.

`uv run --group learn python -m animations.learner_sim` runs the molecule for
20 ns, keeps every shape in `media/learner/shapes.npz`, and writes what five
networks answer to `media/learner/answers.npz`.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import alanine_data, alanine_sim

OUT = Path("media/learner")
PAIRS = np.triu_indices(len(alanine_sim.NAMES), 1)  # 231 of them
WIDTH, HELD, BATCH, PASSES, RATE = 128, 20_000, 4096, 60, 1e-3
STARTS, ASKED = 5, 200
CELL = 5  # degrees


def distances(sites: np.ndarray) -> np.ndarray:
    first, second = PAIRS
    return np.linalg.norm(sites[:, first] - sites[:, second], axis=-1)


def angles(sites: np.ndarray) -> np.ndarray:
    turn = alanine_sim.dihedral
    return np.stack(
        [turn(sites, alanine_sim.PHI), turn(sites, alanine_sim.PSI)], axis=-1
    )


def visited(turns: np.ndarray) -> np.ndarray:
    """Whether the molecule was ever in each cell of the map."""
    cells = np.floor((turns + 180 + CELL / 2) / CELL).astype(int) % (360 // CELL)
    seen = np.zeros((360 // CELL,) * 2, bool)
    seen[cells[:, 0], cells[:, 1]] = True
    return seen


def network() -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(len(PAIRS[0]), WIDTH), nn.SiLU()]
    for _ in range(2):
        layers += [nn.Linear(WIDTH, WIDTH), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(WIDTH, 1))


class Learner:
    """One network, with the scale of the examples it was given."""

    def __init__(self, seed: int, given: torch.Tensor, cost: torch.Tensor) -> None:
        self.dice = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.net = network()
        self.given, self.cost = given, cost
        self.centre, self.spread = given.mean(0), given.std(0)
        self.level, self.scale = cost.mean(), cost.std()

    def __call__(self, given: torch.Tensor) -> torch.Tensor:
        raw = self.net((given - self.centre) / self.spread)[:, 0]
        return raw * self.scale + self.level

    @torch.no_grad()
    def answer(self, given: torch.Tensor) -> np.ndarray:
        return self(given).numpy()

    @torch.no_grad()
    def miss(self, given: torch.Tensor, cost: torch.Tensor) -> float:
        return (self(given) - cost).abs().mean().item()

    def learn(self, held: torch.Tensor, truth: torch.Tensor) -> list[float]:
        """Mean error on the shapes held back, at the start and after each pass."""
        steps = torch.optim.Adam(self.net.parameters(), RATE)
        misses = [self.miss(held, truth)]
        for _ in range(PASSES):
            order = torch.randperm(len(self.given), generator=self.dice)
            for batch in order.split(BATCH):
                off = (self(self.given[batch]) - self.cost[batch]) / self.scale
                steps.zero_grad()
                (off**2).mean().backward()
                steps.step()
            misses.append(self.miss(held, truth))
        return misses


def tensor(values: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.asarray(values, np.float32))


def lessons(shapes: np.ndarray) -> dict[str, np.ndarray]:
    turns = angles(shapes)
    given, cost = tensor(distances(shapes)), tensor(alanine_data.energy(turns))
    order = np.random.default_rng(0).permutation(len(shapes))
    held, kept = order[:HELD], order[HELD:]

    truth, sites, _ = alanine_data.scan()
    exam = tensor(distances(sites.reshape(-1, *sites.shape[2:])))

    def answers(seed: int, more: np.ndarray | None = None):
        inputs, costs = given[kept], cost[kept]
        if more is not None:
            # As many copies as make the new shapes a tenth of the examples.
            copies = len(kept) // (9 * len(more))
            inputs = torch.cat([inputs, exam[more].repeat(copies, 1)])
            costs = torch.cat([costs, tensor(truth.ravel()[more]).repeat(copies)])
        learner = Learner(seed, inputs, costs)
        misses = learner.learn(given[held], cost[held])
        return misses, learner.answer(given[held]), learner.answer(exam)

    first = [answers(seed) for seed in range(STARTS)]
    exams = np.array([found[2] for found in first])
    asked = np.argsort(-exams.std(0))[:ASKED]
    again = [answers(seed, asked) for seed in range(STARTS)]
    return {
        "misses": np.array([found[0] for found in first]),
        "held": held,
        "held_truth": cost[held].numpy(),
        "held_answers": np.array([found[1] for found in first]),
        "exams": exams.reshape(STARTS, *truth.shape),
        "asked": asked,
        "again": np.array([found[2] for found in again]).reshape(STARTS, *truth.shape),
        "again_held": np.array([found[1] for found in again]),
        "seen": visited(turns),
        "turns": turns.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "shapes.npz").exists():
        np.savez_compressed(out / "shapes.npz", sites=alanine_sim.shake())
    with np.load(out / "shapes.npz") as kept:
        found = lessons(kept["sites"])
    np.savez_compressed(out / "answers.npz", **found)


if __name__ == "__main__":
    main()

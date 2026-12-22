"""Train a network on a pendulum's measurements, with and without its equation."""

import argparse
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

STIFFNESS = 9.81  # g/L in 1/s², for a length of 1 m
START = 1.0  # rad
MEASURED, SPAN = 1.6, 6.0  # seconds
MEASUREMENTS, CHECKS = 12, 200
WEIGHT = 0.01  # of the equation's residual in the loss
LAYERS = (1, 48, 48, 48, 1)
EPOCHS, KEPT = 20_000, 100
RATE, SLOWEST = 1e-3, 1e-5  # Adam's step, at the first epoch and the last
DATA = Path("media/pinn/training.npz")


@cache
def pendulum(steps: int = 6000) -> tuple[np.ndarray, np.ndarray]:
    """Times and angles of the full pendulum, by fourth-order Runge-Kutta."""

    def slope(state: np.ndarray) -> np.ndarray:
        return np.array([state[1], -STIFFNESS * np.sin(state[0])])

    h = SPAN / steps
    states = [np.array([START, 0.0])]
    for _ in range(steps):
        y = states[-1]
        a = slope(y)
        b = slope(y + h / 2 * a)
        c = slope(y + h / 2 * b)
        d = slope(y + h * c)
        states.append(y + h / 6 * (a + 2 * b + 2 * c + d))
    return np.linspace(0, SPAN, steps + 1), np.array(states)[:, 0]


def exact(t: np.ndarray) -> np.ndarray:
    return np.interp(t, *pendulum())


class Network:
    """A tanh network of time that also gives its first two time derivatives."""

    def __init__(self, seed: int) -> None:
        dice = np.random.default_rng(seed)
        self.weights = [
            dice.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in pairwise(LAYERS)
        ]
        self.biases = [np.zeros(b) for b in LAYERS[1:]]

    @property
    def parameters(self) -> list[np.ndarray]:
        return self.weights + self.biases

    def __call__(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = 2 * t[:, None] / SPAN - 1
        dz, ddz = np.full_like(z, 2 / SPAN), np.zeros_like(z)
        self.tape = []
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            a, da, dda = z @ w + b, dz @ w, ddz @ w
            self.tape.append((z, dz, ddz, da, dda))
            if i == last:
                return a[:, 0], da[:, 0], dda[:, 0]
            z = np.tanh(a)
            s = 1 - z * z
            dz, ddz = s * da, s * dda - 2 * z * s * da * da
        raise AssertionError

    def gradient(
        self, by_value: np.ndarray, by_slope: np.ndarray, by_bend: np.ndarray
    ) -> list[np.ndarray]:
        """The loss by each parameter, from the loss by the network's outputs."""
        g, dg, ddg = by_value[:, None], by_slope[:, None], by_bend[:, None]
        weights, biases = [], []
        for i in reversed(range(len(self.weights))):
            z, dz, ddz, _, _ = self.tape[i]
            weights.append(z.T @ g + dz.T @ dg + ddz.T @ ddg)
            biases.append(g.sum(0))
            if i == 0:
                break
            w = self.weights[i].T
            g, dg, ddg = g @ w, dg @ w, ddg @ w
            _, _, _, da, dda = self.tape[i - 1]
            s = 1 - z * z
            g = (
                g * s
                - 2 * z * s * da * dg
                - 2 * s * (z * dda + (s - 2 * z * z) * da * da) * ddg
            )
            dg = dg * s - 4 * z * s * da * ddg
            ddg = ddg * s
        return weights[::-1] + biases[::-1]


def loss(
    network: Network, informed: bool, times: np.ndarray, angles: np.ndarray
) -> tuple[float, list[np.ndarray]]:
    """Mean square error of the measurements, plus the equation's if informed."""
    n = len(times)
    checks = np.linspace(0, SPAN, CHECKS) if informed else np.empty(0)
    value, slope, bend = network(np.concatenate([times, checks]))
    miss = value[:n] - angles
    by_value, by_slope, by_bend = (np.zeros_like(value) for _ in range(3))
    by_value[:n] = 2 * miss / n
    total = np.mean(miss**2)
    if informed:
        residual = bend[n:] + STIFFNESS * np.sin(value[n:])
        total += WEIGHT * np.mean(residual**2) + slope[n] ** 2
        push = 2 * WEIGHT * residual / CHECKS
        by_value[n:] = push * STIFFNESS * np.cos(value[n:])
        by_bend[n:] = push
        by_slope[n] = 2 * slope[n]  # the pendulum starts at rest
    return total, network.gradient(by_value, by_slope, by_bend)


def measurements() -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0, MEASURED, MEASUREMENTS)
    return times, exact(times)


def train(informed: bool, seed: int, shown: np.ndarray) -> np.ndarray:
    """The network's curve at the shown times, every KEPT epochs of Adam."""
    network = Network(seed)
    data = measurements()
    first = [np.zeros_like(p) for p in network.parameters]
    second = [np.zeros_like(p) for p in network.parameters]
    curves = [network(shown)[0]]
    for epoch in range(1, EPOCHS + 1):
        _, gradients = loss(network, informed, *data)
        rate = RATE * (SLOWEST / RATE) ** (epoch / EPOCHS)
        for p, g, m, v in zip(
            network.parameters, gradients, first, second, strict=True
        ):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            scale = np.sqrt(v / (1 - 0.999**epoch)) + 1e-8
            p -= rate * m / (1 - 0.9**epoch) / scale
        if epoch % KEPT == 0:
            curves.append(network(shown)[0])
    return np.array(curves)


def error(t: np.ndarray, curve: np.ndarray) -> float:
    """Root mean square error after the last measurement."""
    after = t > MEASURED
    return float(np.sqrt(np.mean((curve[after] - exact(t[after])) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DATA)
    options = parser.parse_args()
    t = np.linspace(0, SPAN, 601)
    curves = {}
    for name, informed in (("data", False), ("physics", True)):
        curves[name] = train(informed, options.seed, t)
        print(name, f"{error(t, curves[name][-1]):.5f} rad", flush=True)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(options.out, t=t, **curves)


if __name__ == "__main__":
    main()

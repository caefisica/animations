"""Sabra shell model of turbulence, averaged at viscosities from 1e-2 to 1e-10."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VISCOSITIES = 10 ** -np.arange(2, 10.01, 0.5)
FORCE = 5e-3 * (1 + 1j)
MEMBERS = 64
WARM_UP = 150.0
AVERAGED = 400.0
LONGEST, TURN = 0.02, 0.3  # of a step: its time, and its turn of the fastest shell


def shells(viscosity: float) -> np.ndarray:
    """Wave numbers, up to well past the scale where viscosity stops the flow."""
    last = np.log2((1e-3 / viscosity**3) ** 0.25)
    return 2.0 ** np.arange(int(np.ceil(last)) + 7)


def transfer(u: np.ndarray, k: np.ndarray) -> np.ndarray:
    """What neighbouring shells give each shell. It adds up to no energy."""
    p = np.zeros((len(u), len(k) + 4), complex)
    p[:, 2:-2] = u
    q = p.conj()
    return 1j * (
        2 * k * p[:, 4:] * q[:, 3:-1]
        - 0.5 * k * p[:, 3:-1] * q[:, 1:-3]
        + 0.25 * k * p[:, 1:-3] * p[:, :-4]
    )


def average(viscosity: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Mean energy of each shell, flux past it, energy put in and energy lost."""
    k = shells(viscosity)
    rng = np.random.default_rng(1)
    phase = np.exp(2j * np.pi * rng.random((MEMBERS, len(k))))
    u = 0.1 * k ** (-1 / 3) * np.exp(-viscosity * k**2 / 4) * phase
    energy, flux, given = np.zeros(len(k)), np.zeros(len(k)), 0.0
    age, before = np.zeros((MEMBERS, 1)), np.zeros(MEMBERS)
    drive = np.zeros(len(k), complex)
    drive[0] = FORCE

    def push(u):
        return transfer(u, k) + drive

    while (age < WARM_UP + AVERAGED).any():
        # Bursts make the small shells turn many times faster than usual.
        speed = (k * np.abs(u)).max(1, keepdims=True)
        dt = np.minimum(LONGEST, TURN / speed)
        first = push(u)
        inside = dt[:, 0] * ((age >= WARM_UP) & (age < WARM_UP + AVERAGED))[:, 0]
        # The step shrinks as a burst grows, so a state counts for half of the
        # step before it and half of the one after. Left ends alone are biased.
        now, before = (before + inside) / 2, inside
        energy += now @ np.abs(u) ** 2
        flux -= np.cumsum(now @ (u.conj() * (first - drive)).real)
        given += now @ (u[:, 0].conj() * FORCE).real
        half = np.exp(-viscosity * k**2 * dt / 2)
        full = half * half
        second = push(half * (u + dt / 2 * first))
        third = push(half * u + dt / 2 * second)
        fourth = push(full * u + dt * half * third)
        u = full * u + dt / 6 * (full * first + 2 * half * (second + third) + fourth)
        age += dt
    span = MEMBERS * AVERAGED
    energy, flux, given = energy / span, flux / span, given / span
    return energy, flux, given, viscosity * float((k**2 * energy).sum())


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    size = len(shells(VISCOSITIES[-1]))
    energy = np.full((len(VISCOSITIES), size), np.nan)
    flux, given, lost = energy.copy(), [], []
    with ProcessPoolExecutor() as pool:
        for i, (e, f, g, d) in enumerate(pool.map(average, VISCOSITIES)):
            energy[i, : len(e)], flux[i, : len(f)] = e, f
            given.append(g)
            lost.append(d)
            print(f"{VISCOSITIES[i]:.1e}  in {g:.3e}  lost {d:.3e}", flush=True)
    np.savez(
        out / "shells.npz",
        viscosity=VISCOSITIES,
        energy=energy,
        flux=flux,
        given=given,
        lost=lost,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("media/cascade"))
    run(parser.parse_args().out)

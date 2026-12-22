import numpy as np
import pytest

from animations import cascade_flow, cascade_shells, cascade_surfaces


def test_the_vortex_loses_the_energy_that_viscosity_takes():
    flow = cascade_flow.Flow(32, 1 / 100)
    dt = 0.02

    def energy():
        return sum(cascade_flow.mean(u * u) for u in flow.velocity(flow.modes)) / 2

    def loss():
        return cascade_flow.mean(flow.spin()) / 100

    start, losses = energy(), [loss()]
    assert start == pytest.approx(1 / 8)
    assert losses[0] == pytest.approx(3 / 4 / 100)
    for _ in range(50):
        flow.step(dt)
        losses.append(loss())
    taken = dt * (sum(losses) - (losses[0] + losses[-1]) / 2)
    assert start - energy() == pytest.approx(taken, rel=1e-3)


def test_shells_pass_energy_on_without_making_any():
    rng = np.random.default_rng(3)
    k = cascade_shells.shells(1e-4)
    u = rng.normal(size=(5, len(k))) + 1j * rng.normal(size=(5, len(k)))
    given = (u.conj() * cascade_shells.transfer(u, k)).real
    assert np.abs(given.sum(1)).max() < 1e-12 * np.abs(given).max()


def test_shells_lose_what_the_force_gives(monkeypatch):
    monkeypatch.setattr(cascade_shells, "WARM_UP", 60.0)
    monkeypatch.setattr(cascade_shells, "AVERAGED", 60.0)
    _, flux, given, lost = cascade_shells.average(1e-2)
    assert lost == pytest.approx(given, rel=0.03)
    assert flux[-1] == pytest.approx(0, abs=1e-3 * given)


def test_the_box_mirrors_its_octant_and_a_ball_keeps_its_radius():
    side = np.linspace(0, 0.5, 17)
    x, y, z = np.meshgrid(side, side, side, indexing="ij")
    box = cascade_surfaces.whole(np.sqrt(x**2 + y**2 + z**2))
    assert box.shape == (33, 33, 33)
    assert np.array_equal(box, box[::-1, ::-1, ::-1])
    centred = np.roll(box[:-1, :-1, :-1], 16, (0, 1, 2))
    points, faces = cascade_surfaces.surface(np.pad(centred, (0, 1), "wrap"), 0.3)
    assert faces.max() == len(points) - 1
    assert np.linalg.norm(points, axis=1) == pytest.approx(0.3, abs=0.003)

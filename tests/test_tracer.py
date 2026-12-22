import numpy as np

from animations import tracer_sim as sim


def test_neighbours_are_every_pair_within_reach():
    rng = np.random.default_rng(3)
    pos = rng.uniform(-0.5, 0.5, (500, 3)) * [*sim.SIDES, sim.DEPTH]
    pos[:, 1] += 5 * sim.SIDES[1]  # paths are never wrapped
    found = {tuple(sorted(pair)) for pair in np.stack(sim.neighbours(pos), 1).tolist()}
    i, j = np.triu_indices(len(pos), 1)
    limit = np.where(i == 0, sim.CUTOFF * (1 + sim.BALL) / 2, sim.CUTOFF) + sim.SKIN
    near = np.linalg.norm(sim.apart(pos, i, j), axis=1) < limit
    assert found == set(zip(i[near].tolist(), j[near].tolist(), strict=True))


def test_force_is_the_slope_of_the_energy():
    pos = sim.start()
    pos += np.random.default_rng(4).normal(0, 0.03, pos.shape)
    pairs = sim.neighbours(pos)
    force, _ = sim.forces(pos, pairs)
    atom = int(np.argmax(np.abs(pos[:, 2])))  # beyond a wall
    for body in (0, atom):
        for axis in range(3):
            step = np.zeros_like(pos)
            step[body, axis] = 1e-5
            up, down = (sim.forces(pos + s * step, pairs)[1] for s in (1, -1))
            assert abs((down - up) / 2e-5 - force[body, axis]) < 1e-3


def test_run_without_thermostat_keeps_its_energy():
    pos = sim.start()
    mass = sim.masses(len(pos))
    vel = np.random.default_rng(5).normal(size=pos.shape) / np.sqrt(mass)
    energies = []
    for _ in range(12):
        pos, vel, energy = sim.advance(pos, vel)
        energies.append(energy / len(pos))
    assert np.ptp(energies[2:]) < 5e-3

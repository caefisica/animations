import numpy as np
import pytest

from animations import phonon_sim


def test_a_wave_slides_the_whole_crystal_for_free():
    frequencies, _ = phonon_sim.modes(np.zeros(2), phonon_sim.rest())
    assert frequencies == pytest.approx([0, 0], abs=1e-9)


def test_equivalent_waves_share_their_frequencies():
    star, _ = phonon_sim.stars()
    frequencies, _ = phonon_sim.modes(
        phonon_sim.grid().reshape(-1, 2), phonon_sim.rest()
    )
    for branch in frequencies.T:
        mean = np.bincount(star, branch) / np.bincount(star)
        assert branch == pytest.approx(mean[star], abs=1e-9)


def test_the_two_branches_meet_at_k():
    third = phonon_sim.SIDE // 3
    corner = phonon_sim.grid()[2 * third, third]
    slow, fast = phonon_sim.modes(corner, phonon_sim.rest())[0]
    assert slow == pytest.approx(fast)


def test_the_route_moves_one_step_at_a_time():
    points = phonon_sim.grid()[tuple(phonon_sim.route().T)]
    sizes = np.hypot(*points.T)
    assert sizes[0] == sizes[-1] == 0
    assert sizes.max() == pytest.approx(4 * np.pi / 3)
    assert np.abs(np.diff(sizes)).max() <= np.pi / 12 + 1e-9


def test_a_crystal_left_alone_keeps_its_energy():
    crystal = phonon_sim.Crystal(20, seed=1)

    def energy():
        return crystal.potential + phonon_sim.MASS * (crystal.speeds**2).sum() / 2

    for _ in range(100):
        crystal.advance()
    before = energy()
    for _ in range(1000):
        crystal.advance()
    assert energy() == pytest.approx(before, abs=0.01 * phonon_sim.SIDE**2)


def test_the_spectrum_of_a_mode_integrates_to_one():
    crystal = phonon_sim.Crystal(5, seed=2)
    samples = 400
    spectrum = phonon_sim.Spectrum(samples)
    times = phonon_sim.SAMPLE * phonon_sim.STEP * np.arange(samples)
    size = phonon_sim.SIDE * (2 * crystal.temperature / phonon_sim.MASS) ** 0.5
    wave = size * np.cos(2 * np.pi * 0.75 * times)
    spectrum.add(np.broadcast_to(wave[:, None, None, None], (samples, 48, 48, 2)))
    density = spectrum.mean(crystal.temperature)
    assert density.argmax(-1) == pytest.approx(
        0.75 * samples * phonon_sim.SAMPLE * phonon_sim.STEP
    )
    assert density.sum(-1) / (samples * 0.2) == pytest.approx(1, rel=0.01)

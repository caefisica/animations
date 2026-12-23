import numpy as np
import pytest

from animations import drop_data
from animations.drop_sim import graphite
from animations.water import MODELS, molecules


@pytest.mark.parametrize("name", MODELS)
def test_molecules_keep_the_shape_of_their_model(name):
    spots = np.zeros((20, 3))
    oxygen, one, two = molecules(MODELS[name], spots, np.random.default_rng(1))[
        :, :3
    ].transpose(1, 0, 2)
    bonds = np.linalg.norm([one - oxygen, two - oxygen], axis=-1)
    cosine = ((one - oxygen) * (two - oxygen)).sum(-1) / bonds.prod(0)
    long, wide = (0.1, 109.47) if name == "SPC/E" else (0.09572, 104.52)
    if name == "OPC":
        long, wide = 0.08724, 103.6
    assert bonds == pytest.approx(np.full((2, 20), long), abs=1e-5)
    assert np.degrees(np.arccos(cosine)) == pytest.approx(np.full(20, wide), abs=0.01)


def test_each_carbon_has_three_neighbours():
    carbons, box = graphite()
    assert len(carbons) == 11808
    sheet = carbons[carbons[:, 2] == 0][:, :2]
    gaps = sheet[:200, None] - sheet[None]
    gaps -= box[:2] * np.round(gaps / box[:2])
    far = np.linalg.norm(gaps, axis=-1)
    assert np.all(((far > 0) & (far < 0.15)).sum(1) == 3)


@pytest.mark.parametrize("angle", [61, 84, 124])
def test_the_angle_of_a_known_drop_is_found(angle):
    radius = 3.2
    middle = drop_data.WALL - radius * np.cos(np.radians(angle))
    far = (drop_data.ACROSS[1:] + drop_data.ACROSS[:-1]) / 2
    high = (drop_data.UP[1:] + drop_data.UP[:-1]) / 2
    depth = radius - np.hypot(far[:, None], high - middle)
    density = 1000 / (1 + np.exp(-depth / 0.08)) * (high > drop_data.WALL)
    found = drop_data.Shape(density, *drop_data.fitted(density))
    assert found.angle() == pytest.approx(angle, abs=1.5)


def test_a_drop_across_the_walls_of_the_box_is_centred():
    box = np.array([10.0, 10.0, 12.0])
    spots = np.random.default_rng(2).normal(0, 0.8, (4000, 3)) + [9.8, 0.1, 5]
    middle = drop_data.centre(spots[None] % box, box)[0]
    gap = middle - [9.8, 0.1]
    assert gap - box[:2] * np.round(gap / box[:2]) == pytest.approx([0, 0], abs=0.05)

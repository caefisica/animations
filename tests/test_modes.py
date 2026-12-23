import numpy as np

from animations.modes_data import excess, laid, modes, needed, path


def test_modes_of_known_motion() -> None:
    draws = np.random.default_rng(1)
    shape = 20 * draws.normal(size=(30, 3))
    swings = draws.normal(size=(2, 400))
    away = np.zeros((2, 400, 30, 3))
    away[..., 4, 0] = 3 * swings
    turn = np.linalg.qr(draws.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    runs = list((shape + away) @ turn + 7)
    sizes, vectors, along = modes(runs)
    weight = (vectors[:, 0].reshape(-1, 3) ** 2).sum(1)
    assert sizes[0] / sizes.sum() > 0.98
    assert weight.argmax() == 4
    assert abs(np.corrcoef(along.ravel(), swings.ravel())[0, 1]) > 0.99


def test_laying_undoes_a_turn_and_never_mirrors() -> None:
    shape = np.random.default_rng(2).normal(size=(12, 3))
    shape -= shape.mean(0)
    cos, sin = np.cos(1.1), np.sin(1.1)
    turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    mirrored = shape * [1, 1, -1]
    held = laid(np.array([shape @ turn + 5, mirrored]), shape)
    assert np.allclose(held[0], shape)
    assert not np.allclose(held[1], shape, atol=0.1)


def test_counting_modes() -> None:
    sizes = np.array([5.0, 3, 1, 1])
    assert needed(sizes, 0.4) == 1
    assert needed(sizes, 0.75) == 2
    assert needed(sizes, 0.85) == 3


def test_two_states_are_flatter_than_a_gaussian() -> None:
    values = np.random.default_rng(3).normal(size=20000)
    assert abs(excess(values)) < 0.1
    assert excess(np.concatenate([values - 4, values + 4])) < -1


def test_path_is_ordered_and_avoids_the_far_snapshot() -> None:
    along = np.arange(12.0)
    places = np.zeros((12, 1, 3))
    places[[1, 4, 7, 10], 0, 1] = 50
    chosen = path(places, along, 4)
    assert (np.diff(along[chosen]) > 0).all()
    assert not places[chosen].any()

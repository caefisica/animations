import numpy as np
import pytest

from animations import duplex_data as data


def ring(phase: float, height: float) -> list[float]:
    """The five torsions of a sugar, by the definition of the phase."""
    turns = np.radians(phase + 144 * (np.arange(5) - 2))
    return list(height * np.cos(turns))


def test_torsion_has_the_sign_of_a_right_handed_turn():
    a, b, c = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1]])
    d = np.array([np.cos(np.pi / 3), np.sin(np.pi / 3), 1])
    assert data.torsion(a, b, c, d) == pytest.approx(60)


@pytest.mark.parametrize("phase", [18, 90, 162, 300])
def test_pucker_returns_the_phase_and_size_it_was_built_from(monkeypatch, phase):
    turns = iter(ring(phase, 38))
    monkeypatch.setattr(data, "torsion", lambda *_: np.array(next(turns)))

    class Still:
        def atoms(self, _):
            return np.zeros(3)

    found, height = data.pucker(Still())
    assert found == pytest.approx(phase)
    assert height == pytest.approx(38)


def test_every_phosphate_over_the_groove_exists_once():
    ones, others = zip(*data.facing(), strict=True)
    assert len(set(ones)) == len(ones) and len(set(others)) == len(others)
    assert min(ones + others) >= 0 and max(ones + others) <= data.PAIRS - 2


def run(tmp_path, turn: float, shift: float):
    """Two strands on ideal helices, turned as a whole and split by the box."""
    rows, box = [], 60.0
    for strand in range(2):
        for k in range(data.PAIRS):
            level = k if strand == 0 else data.PAIRS - 1 - k
            for name, radius, ahead in (
                ("P", 9.0, 0),
                ("C1'", 5.5, 10),
                ("O5'", 8.0, 5),
            ):
                if name == "P" and k == 0:
                    continue
                angle = np.radians(turn * level + ahead + 150 * strand)
                at = radius * np.cos(angle), radius * np.sin(angle), 3.3 * level
                rows.append((name, "G", strand * data.PAIRS + k, *at))
    places = np.array([row[3:] for row in rows])
    places = places[:, [2, 0, 1]] + shift
    places[len(rows) // 2 :] += box
    # One potassium 3.5 Å from the first phosphate, in the next box over.
    first = next(i for i, row in enumerate(rows) if row[0] == "P")
    ion = places[first] + (0, 0, 3.5 - box)
    places = np.vstack([places, ion, ion + 20])
    kept = np.repeat(np.rint(100 * places).astype(np.int32)[None], 4, 0)
    path = tmp_path / "run.npz"
    np.savez(
        path,
        name=np.array([row[0] for row in rows] + ["K", "CL"]),
        residue=np.array([row[1] for row in rows] + ["K", "CL"]),
        step=np.array([row[2] for row in rows] + [20, 21]),
        places=kept,
        boxes=np.full(4, box / 10),
        every=100,
    )
    return data.Duplex(path)


@pytest.mark.parametrize("turn", [31.0, 36.0])
def test_twist_of_an_ideal_helix_survives_a_box_that_splits_it(tmp_path, turn):
    duplex = run(tmp_path, turn, shift=4.0)
    assert data.twist(duplex) == pytest.approx(np.full(4, turn), abs=0.2)
    assert np.ptp(duplex.atoms("C1'")[0, :, 2]) == pytest.approx(29.7, abs=0.1)


def test_an_ion_in_the_next_box_still_touches_its_phosphate(tmp_path):
    duplex = run(tmp_path, 33.0, shift=4.0)
    assert data.potassium(duplex).min() == pytest.approx(3.5, abs=0.05)
    assert list(data.touching(duplex)) == [1] * 4

import numpy as np
import pytest

from animations.attractors import page
from animations.attractors.reels import REELS
from animations.attractors.render import FRAMES, trace, visibility
from animations.attractors.tube import RADIUS, TubeScene


@pytest.mark.parametrize("name", REELS)
def test_the_orbit_stays_clear_of_the_text_and_the_edges(name):
    reel = REELS[name]
    points, counts = trace(reel)
    assert len(counts) == FRAMES and counts[-1] == len(points)

    parameters = page.EQUATIONS[len(reel.copy.equations) - 1][0] + 51
    bar = 1416
    for frame in range(0, FRAMES, 30):
        xy = reel.camera.project(points[: counts[frame]], frame / FRAMES)
        assert xy[:, 0].min() > RADIUS and xy[:, 0].max() < 1080 - RADIUS
        assert xy[:, 1].min() > parameters + RADIUS and xy[:, 1].max() < bar - RADIUS


def test_the_tube_is_drawn_where_the_camera_projects_it():
    camera = REELS["lorenz"].camera
    corner = np.array(camera.center) + [6.0, -9.0, 12.0]
    points = np.linspace(camera.center, corner, 50)
    scene = TubeScene(camera)
    scene.add(points, np.linspace(0.0, 1.0, 50))
    for share in (0.0, 0.8):
        image = scene.frame(share).astype(int)
        rows, columns = np.nonzero(np.abs(image - image[0, 0]).sum(axis=2) > 60)
        drawn = np.array([columns.min(), columns.max(), rows.min(), rows.max()])
        xy = camera.project(points, share)
        ends = np.array([*np.sort(xy[[0, -1], 0]), *np.sort(xy[[0, -1], 1])])
        assert drawn == pytest.approx(ends, abs=RADIUS + 2)
    scene.close()


def test_the_page_is_full_at_the_start_and_gone_at_the_end():
    shown = [visibility(frame) for frame in range(FRAMES + 1)]
    assert shown[0] == 1 and shown[FRAMES] == 0
    assert np.all(np.diff(shown) <= 0)

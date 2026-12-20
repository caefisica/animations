import subprocess

import pytest

from animations import review


@pytest.fixture
def clip(tmp_path):
    """Three seconds of motion, then three seconds of one still color, no audio."""
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=270x480:rate=15:duration=3",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=270x480:rate=15:duration=3",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1[v]",
            "-map",
            "[v]",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_review_finds_the_still_tail_and_writes_a_sheet(clip):
    report = review.review(clip)

    assert report.has_audio is False
    assert report.duration == pytest.approx(6.0, abs=0.2)
    [(start, end)] = report.dead_stretches
    assert start == pytest.approx(3.0, abs=0.4)
    assert end == pytest.approx(6.0, abs=0.4)
    assert clip.with_suffix(".sheet.png").stat().st_size > 0

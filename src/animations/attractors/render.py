"""Render attractor reels: `python -m animations.attractors.render NAME... [--out DIR]`."""

import argparse
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from animations import chaos
from animations.attractors import page
from animations.attractors.reels import REELS, Reel
from animations.attractors.tube import TubeScene

FPS = 30
FRAMES = 240
FADE = 20  # frames the page takes to fade to paper at the end
SPACING = 1  # pixels between the points of the drawn tube; wider ones crease tight bends
OVERLAP = 3  # points each piece of tube shares with the one before


def trace(reel: Reel) -> tuple[np.ndarray, np.ndarray]:
    """The orbit, and for each frame the number of its points on the page."""
    head = int(np.ceil(reel.drawn / reel.step))
    each = int(np.ceil(reel.rate / FPS / reel.step))
    first = chaos.orbit(reel.flow, np.array(reel.start), head + 1, reel.drawn / head)
    rest = chaos.orbit(reel.flow, first[-1], (FRAMES - 1) * each + 1, reel.rate / FPS / each)
    return np.vstack([first, rest[1:]]), len(first) + each * np.arange(FRAMES)


def thin(points: np.ndarray, spacing: float) -> np.ndarray:
    """Indices of points about `spacing` apart along the orbit. The integration
    needs far finer steps than the tube does."""
    lengths = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    return np.flatnonzero(np.diff(lengths // spacing, prepend=-1, append=-1))


def visibility(frame: int) -> float:
    """1 while the page is fully inked, easing to 0 after the last frame."""
    left = np.clip((FRAMES - frame) / FADE, 0, 1)
    return float(left * left * (3 - 2 * left))


def frames(reel: Reel) -> Iterator[np.ndarray]:
    points, counts = trace(reel)
    speeds = np.linalg.norm(reel.flow(points.T), axis=0)
    limits = (float(speeds.min()), float(speeds.max()))
    exponents = reel.exponents()
    paper = page.draw(
        reel.copy,
        page.Numbers(
            *limits, exponents[0], chaos.kaplan_yorke(exponents), exponents.sum()
        ),
    ).astype(np.uint16)
    blank = int(paper.max())

    kept = thin(points, SPACING / reel.camera.pixels_per_unit(0.5))
    points, speeds = points[kept], speeds[kept]
    counts = np.searchsorted(kept, counts)

    scene = TubeScene(reel.camera)
    drawn = 0
    for index, count in enumerate(counts):
        piece = slice(max(drawn - OVERLAP, 0), count)
        scene.add(points[piece], speeds[piece])
        drawn = count
        # Ink only darkens and the tube never crosses the text, so the darker
        # of the two layers is the page.
        inked = np.minimum(paper, scene.frame(index / FRAMES))
        yield (blank - (blank - inked) * visibility(index)).astype(np.uint8)
    scene.close()


def encode(images: Iterator[np.ndarray], video: Path) -> None:
    command = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(video),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for image in images:
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed on {video}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=REELS)
    parser.add_argument("--out", type=Path, default=Path("media"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        video = args.out / f"{name}.mp4"
        encode(frames(REELS[name]), video)
        print(video)


if __name__ == "__main__":
    main()

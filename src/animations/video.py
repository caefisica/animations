"""Encode frames of 1080x1920 as the MP4 the site and Instagram play."""

import os
import subprocess
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FPS = 30


def paint_all(
    paint: Callable[[Sequence[int]], list[np.ndarray]],
    frames: Sequence[int],
    chunk: int = 20,
) -> Iterator[np.ndarray]:
    """Images of all frames in order, painted a chunk at a time on half the cores."""
    chunks = [frames[i : i + chunk] for i in range(0, len(frames), chunk)]
    workers = max(os.cpu_count() // 2, 1)
    with ProcessPoolExecutor(workers) as pool:
        for images in pool.map(paint, chunks, buffersize=workers):
            yield from images


def encode(images: Iterable[np.ndarray], video: Path, crf: int = 18) -> None:
    command = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(video),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for image in images:
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed on {video}")

"""Review a rendered reel before anyone calls it done.

`uv run python -m animations.review VIDEO` writes `VIDEO.sheet.png`, a labelled
contact sheet at even times, and prints the facts a viewer would notice: length,
size, audio, and every stretch where nothing moves. Look at the sheet. A clean
report does not replace it.
"""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_FPS = 10
SAMPLE_SIZE = (135, 240)
# A frame pair counts as still below this mean pixel change (0 to 255).
STILL_LEVEL = 0.05
# A still stretch this long reads as a stop. A scene that fades in before its
# motion starts, or ends on a static wait, stops for about a second.
DEAD_SECONDS = 0.5
SHEET_FRAMES = 10
SHEET_COLUMNS = 5
TILE_WIDTH, TILE_HEIGHT = 270, 480


@dataclass(frozen=True)
class Report:
    duration: float
    width: int
    height: int
    has_audio: bool
    dead_stretches: list[tuple[float, float]]


def probe(video: Path) -> tuple[float, int, int, bool]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height:format=duration",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    info = json.loads(out)
    picture = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return (
        float(info["format"]["duration"]),
        picture["width"],
        picture["height"],
        has_audio,
    )


def sample_frames(video: Path) -> np.ndarray:
    """Gray frames at SAMPLE_FPS, shape (n, height, width)."""
    w, h = SAMPLE_SIZE
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"fps={SAMPLE_FPS},scale={w}:{h},format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w)


def dead_stretches(frames: np.ndarray) -> list[tuple[float, float]]:
    """Time ranges in seconds where consecutive frames barely differ."""
    change = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))
    stretches = []
    start = None
    for i, is_still in enumerate(np.append(change < STILL_LEVEL, False)):
        if is_still and start is None:
            start = i
        elif not is_still and start is not None:
            if (i - start) / SAMPLE_FPS >= DEAD_SECONDS:
                stretches.append((start / SAMPLE_FPS, i / SAMPLE_FPS))
            start = None
    return stretches


def write_sheet(video: Path, duration: float, out: Path) -> None:
    times = np.linspace(0.1, max(duration - 0.1, 0.1), SHEET_FRAMES)
    tiles = [
        f"[0:v]trim=start={t:.2f},setpts=PTS-STARTPTS,select='eq(n,0)',"
        f"scale={TILE_WIDTH}:{TILE_HEIGHT},drawtext=text='{t:.1f}s':x=8:y=8:"
        f"fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[f{i}]"
        for i, t in enumerate(times)
    ]
    inputs = "".join(f"[f{i}]" for i in range(SHEET_FRAMES))
    layout = "|".join(
        f"{(i % SHEET_COLUMNS) * TILE_WIDTH}_{(i // SHEET_COLUMNS) * TILE_HEIGHT}"
        for i in range(SHEET_FRAMES)
    )
    graph = (
        f"{';'.join(tiles)};{inputs}xstack=inputs={SHEET_FRAMES}:layout={layout}[sheet]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-filter_complex",
            graph,
            "-map",
            "[sheet]",
            "-frames:v",
            "1",
            str(out),
        ],
        check=True,
    )


def review(video: Path) -> Report:
    duration, width, height, has_audio = probe(video)
    write_sheet(video, duration, video.with_suffix(".sheet.png"))
    return Report(
        duration, width, height, has_audio, dead_stretches(sample_frames(video))
    )


def main() -> None:
    video = Path(sys.argv[1])
    report = review(video)
    print(f"{video.name}: {report.duration:.1f} s, {report.width}x{report.height}")
    print("audio: " + ("yes" if report.has_audio else "none"))
    for start, end in report.dead_stretches:
        print(f"nothing moves from {start:.1f} s to {end:.1f} s")
    print(f"sheet: {video.with_suffix('.sheet.png')}")


if __name__ == "__main__":
    main()

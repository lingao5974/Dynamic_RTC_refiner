#!/usr/bin/env python3
"""Benchmark OpenCV vs ffmpeg video decoding for Daimon/LeRobot mp4 files."""

from __future__ import annotations

import argparse
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def _discover_videos(data_dir: Path, limit: int) -> list[Path]:
    patterns = [
        "videos/chunk-*/observation.images.camera_f/*.mp4",
        "videos/chunk-*/observation.images.camera_l/*.mp4",
        "videos/chunk-*/observation.tactile_videos.sensor_left.defm/*.mp4",
        "videos/chunk-*/observation.tactile_videos.sensor_right.defm/*.mp4",
    ]
    videos: list[Path] = []
    for pattern in patterns:
        videos.extend(sorted(data_dir.glob(pattern)))
    if not videos:
        raise FileNotFoundError(f"No Daimon/LeRobot mp4 videos found under {data_dir}")
    return videos[:limit]


def _decode_opencv(video_path: Path, image_size: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"OpenCV could not open video: {video_path}")

    frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_bgr = cv2.resize(frame_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"OpenCV decoded zero frames: {video_path}")
    return np.asarray(frames, dtype=np.uint8)


def _decode_ffmpeg(video_path: Path, image_size: int, ffmpeg_bin: str) -> np.ndarray:
    if shutil.which(ffmpeg_bin) is None:
        raise FileNotFoundError(f"ffmpeg binary not found: {ffmpeg_bin}")

    frame_bytes = image_size * image_size * 3
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={image_size}:{image_size}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed for {video_path}: {stderr}")
    if len(proc.stdout) == 0 or len(proc.stdout) % frame_bytes != 0:
        raise RuntimeError(
            f"ffmpeg produced invalid raw output size {len(proc.stdout)} for frame size {frame_bytes}"
        )
    frame_count = len(proc.stdout) // frame_bytes
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(frame_count, image_size, image_size, 3).copy()


def _time_decode(name: str, decode_fn, repeats: int) -> tuple[list[float], int, tuple[int, ...]]:
    times = []
    frame_count = 0
    shape: tuple[int, ...] = ()
    for _ in range(repeats):
        start = time.perf_counter()
        frames = decode_fn()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        frame_count = int(frames.shape[0])
        shape = tuple(frames.shape)
        del frames
    if frame_count <= 0:
        raise RuntimeError(f"{name} decoded zero frames")
    return times, frame_count, shape


def _print_result(method: str, times: list[float], frame_count: int, shape: tuple[int, ...]) -> None:
    mean_s = statistics.mean(times)
    min_s = min(times)
    fps_mean = frame_count / mean_s
    fps_best = frame_count / min_s
    print(
        f"  {method:<8} frames={frame_count:<5d} shape={shape} "
        f"mean={mean_s:.4f}s best={min_s:.4f}s fps_mean={fps_mean:.1f} fps_best={fps_best:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, action="append", help="Video path. Can be passed multiple times.")
    parser.add_argument("--data_dir", type=Path, help="Daimon/LeRobot root directory; auto-discovers mp4 files.")
    parser.add_argument("--limit", type=int, default=4, help="Max videos to benchmark when using --data_dir.")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ffmpeg_bin", default="ffmpeg")
    parser.add_argument("--skip_ffmpeg", action="store_true")
    parser.add_argument("--skip_opencv", action="store_true")
    args = parser.parse_args()

    if args.video:
        videos = [path.expanduser().resolve() for path in args.video]
    elif args.data_dir:
        videos = _discover_videos(args.data_dir.expanduser().resolve(), args.limit)
    else:
        raise SystemExit("Pass either --video <mp4> or --data_dir <lerobot_root>.")

    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")

    print(f"videos={len(videos)} image_size={args.image_size} repeats={args.repeats} warmup={args.warmup}")
    print(f"opencv={cv2.__version__} ffmpeg_bin={args.ffmpeg_bin!r} ffmpeg_found={shutil.which(args.ffmpeg_bin) is not None}")

    for video_path in videos:
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        print(f"\n{video_path}")

        if not args.skip_opencv:
            for _ in range(args.warmup):
                _decode_opencv(video_path, args.image_size)
            times, frame_count, shape = _time_decode(
                "opencv",
                lambda: _decode_opencv(video_path, args.image_size),
                args.repeats,
            )
            _print_result("opencv", times, frame_count, shape)

        if not args.skip_ffmpeg:
            try:
                for _ in range(args.warmup):
                    _decode_ffmpeg(video_path, args.image_size, args.ffmpeg_bin)
                times, frame_count, shape = _time_decode(
                    "ffmpeg",
                    lambda: _decode_ffmpeg(video_path, args.image_size, args.ffmpeg_bin),
                    args.repeats,
                )
                _print_result("ffmpeg", times, frame_count, shape)
            except Exception as exc:
                print(f"  ffmpeg   skipped/failed: {exc}")


if __name__ == "__main__":
    main()

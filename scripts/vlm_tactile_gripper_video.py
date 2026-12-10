"""Native 90Hz tactile replay with progressively revealed comparison curves."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from openpi.dataset_vlm_tactile_gripper import chunk_start

VIDEO_LAYOUT = {"name": "tactile_progressive_curves_v1", "width": 1280, "height": 960, "fps": 90}
GT_COLOR = (95, 220, 100)
PRED_COLOR = (65, 165, 255)
ERROR_COLOR = (240, 185, 85)
TEXT_COLOR = (220, 225, 230)


def put_text(canvas, value, point, *, color=TEXT_COLOR, scale=0.5):
    cv2.putText(canvas, value, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class ProgressiveCurves:
    """Fixed axes with only past/current trace segments; gaps remain disconnected."""

    def __init__(self, rows):
        if not rows:
            raise ValueError("Need timeline rows to render a video")
        self.rows = rows
        self.history = np.full((VIDEO_LAYOUT["height"], VIDEO_LAYOUT["width"], 3), 22, dtype=np.uint8)
        times = np.array([row["time_seconds"] for row in rows], dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Video timestamps must be finite and strictly increasing")
        duration = max(times[-1] - times[0], 1 / 90)
        self.x = np.rint(105 + (times - times[0]) / duration * (1240 - 105)).astype(int)
        true = np.array([row["target_delta"] for row in rows], dtype=float)
        predicted = np.array([np.nan if row["pred_delta"] is None else row["pred_delta"] for row in rows])
        current = np.array([row["current_pos"] for row in rows], dtype=float)
        self.series, self.panels = [], []
        self.last_index = -1
        panel_specs = [
            ("Delta pos", 435, [(true, GT_COLOR), (predicted, PRED_COLOR)], True),
            ("Absolute delta error", 610, [(np.abs(predicted - true), ERROR_COLOR)], True),
            ("Next position (one-step)", 785, [(current + true, GT_COLOR), (current + predicted, PRED_COLOR)], False),
        ]
        for title, top, series, include_zero in panel_specs:
            bottom = top + 120
            finite = np.concatenate([values[np.isfinite(values)] for values, _ in series])
            low, high = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 0.0)
            if include_zero:
                low, high = min(0.0, low), max(0.0, high)
            padding = max((high - low) * 0.12, max(abs(low), abs(high)) * 1e-4, 1e-8)
            low, high = low - padding, high + padding
            cv2.rectangle(self.history, (105, top), (1240, bottom), (29, 31, 34), -1)
            put_text(self.history, title, (105, top - 14), scale=0.55)
            for value in np.linspace(low, high, 4):
                y = round(bottom - (value - low) / (high - low) * (bottom - top))
                cv2.line(self.history, (105, y), (1240, y), (60, 62, 65), 1)
                put_text(self.history, f"{value:.3g}", (8, y + 4), scale=0.43)
            for value in np.linspace(times[0], times[-1], 6):
                x = round(105 + (value - times[0]) / duration * (1240 - 105))
                cv2.line(self.history, (x, top), (x, bottom), (60, 62, 65), 1)
                put_text(self.history, f"{value:.2f}s", (max(105, x - 22), bottom + 20), scale=0.43)
            cv2.rectangle(self.history, (105, top), (1240, bottom), (120, 125, 130), 1)
            self.panels.append((top, bottom))
            for values, color in series:
                valid = np.isfinite(values)
                y = np.full(len(values), bottom, dtype=int)
                y[valid] = np.rint(bottom - (values[valid] - low) / (high - low) * (bottom - top)).astype(int)
                self.series.append((np.column_stack((self.x, y)), valid, color))
        put_text(self.history, "GT", (510, 421), color=GT_COLOR)
        put_text(self.history, "Prediction", (570, 421), color=PRED_COLOR)
        put_text(self.history, "GT", (510, 771), color=GT_COLOR)
        put_text(self.history, "Current pos + prediction", (570, 771), color=PRED_COLOR)
        put_text(
            self.history,
            "Native 90Hz | progressive curves | UNSCORED keeps prediction gaps | recorded one-step replay",
            (105, 950),
            scale=0.48,
        )

    def frame(self, index):
        if index != self.last_index + 1:
            raise ValueError("Render video frames sequentially")
        for points, valid, color in self.series:
            if not valid[index]:
                continue
            point = tuple(points[index])
            adjacent = index > 0 and self.rows[index]["native_frame"] == self.rows[index - 1]["native_frame"] + 1
            if adjacent and valid[index - 1]:
                cv2.line(self.history, tuple(points[index - 1]), point, color, 2, cv2.LINE_AA)
            else:
                cv2.circle(self.history, point, 1, color, -1, cv2.LINE_AA)
        canvas = self.history.copy()
        for top, bottom in self.panels:
            cv2.line(canvas, (int(self.x[index]), top), (int(self.x[index]), bottom), (195, 195, 195), 1)
        for points, valid, color in self.series:
            if valid[index]:
                cv2.circle(canvas, tuple(points[index]), 4, color, -1, cv2.LINE_AA)
        self.last_index = index
        return canvas


def write_video(episode, rows, store, path, *, overwrite=False):
    """Commit a complete H264 movie atomically; an interrupted render preserves the old video."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg missing; use --no-video")
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    curves = ProgressiveCurves(rows)
    process = None
    with tempfile.NamedTemporaryFile(prefix=".comparison-", suffix=".mp4", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    temporary.unlink()
    try:
        with path.with_suffix(".ffmpeg.log").open("w+b") as log:
            try:
                process = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-nostdin",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "bgr24",
                        "-video_size",
                        f"{VIDEO_LAYOUT['width']}x{VIDEO_LAYOUT['height']}",
                        "-framerate",
                        "90",
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "20",
                        "-threads",
                        "1",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-n",
                        str(temporary),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=log,
                )
                for index, row in enumerate(rows):
                    t = row["native_frame"]
                    images = store.read(episode, chunk_start(t))[t % 90]
                    canvas = curves.frame(index)
                    for side, image in enumerate(images):
                        left = 180 + side * 640
                        display = cv2.cvtColor(image.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
                        canvas[70:350, left : left + 280] = cv2.resize(display, (280, 280))
                        put_text(canvas, ("LEFT", "RIGHT")[side] + " defm_change", (left, 372), scale=0.6)
                    put_text(canvas, episode.key, (16, 25), scale=0.65)
                    put_text(canvas, f"Frame {t} | {row['time_seconds']:.3f}s | native 90Hz", (780, 25), scale=0.6)
                    put_text(
                        canvas,
                        f"Phase: {row['phase_name']} | actual contacts L={int(episode.contacts[t, 0])} "
                        f"R={int(episode.contacts[t, 1])}",
                        (16, 50),
                        scale=0.55,
                    )
                    prediction = "UNSCORED" if row["pred_delta"] is None else f"{row['pred_delta']:+.7f}"
                    error = (
                        "UNSCORED"
                        if row["pred_delta"] is None
                        else f"{abs(row['pred_delta'] - row['target_delta']):.7f}"
                    )
                    put_text(canvas, f"GT delta {row['target_delta']:+.7f}", (105, 399), color=GT_COLOR, scale=0.6)
                    put_text(canvas, f"Pred delta {prediction}", (505, 399), color=PRED_COLOR, scale=0.6)
                    put_text(canvas, f"Abs error {error}", (930, 399), color=ERROR_COLOR, scale=0.55)
                    process.stdin.write(canvas.tobytes())
                process.stdin.close()
                if process.wait(timeout=60):
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace"))
            finally:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
                if process is not None and process.stdin and not process.stdin.closed:
                    process.stdin.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

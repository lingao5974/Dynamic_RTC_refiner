#!/usr/bin/env python3
"""Parse FTP1 training logs and plot block-averaged loss curves."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import re

_TRAIN_LINE_RE = re.compile(
    r"Train step=(?P<step>\d+).*?avg_loss=(?P<avg>[-+0-9.eE]+).*?current_loss=(?P<current>[-+0-9.eE]+)"
)
_STEP_LOSS_PATTERNS = (
    re.compile(r"(?:step|step[=: ])[=: ]*(?P<step>\d+).*?(?:loss|current_loss)[=: ]*(?P<loss>[-+0-9.eE]+)"),
    re.compile(r"(?:loss|current_loss)[=: ]*(?P<loss>[-+0-9.eE]+).*?(?:step|step[=: ])[=: ]*(?P<step>\d+)"),
)


@dataclass(frozen=True)
class LossPoint:
    step: int
    loss: float
    count: int
    source: str


def _parse_log(log_path: Path) -> tuple[list[LossPoint], list[tuple[int, float]]]:
    averaged: dict[int, LossPoint] = {}
    per_step: dict[int, float] = {}

    with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
        for line in log_file:
            match = _TRAIN_LINE_RE.search(line)
            if match:
                step = int(match.group("step"))
                averaged[step] = LossPoint(step, float(match.group("avg")), 0, "logged_avg_loss")
                per_step.setdefault(step, float(match.group("current")))
                continue

            for pattern in _STEP_LOSS_PATTERNS:
                match = pattern.search(line)
                if match:
                    per_step[int(match.group("step"))] = float(match.group("loss"))
                    break

    return sorted(averaged.values(), key=lambda point: point.step), sorted(per_step.items())


def _discover_logs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"log path does not exist: {path}")
    logs = sorted(candidate for candidate in path.glob("*.log") if candidate.is_file())
    if not logs:
        raise FileNotFoundError(f"no *.log files found directly under: {path}")
    return logs


def _block_average(per_step: list[tuple[int, float]], interval: int) -> list[LossPoint]:
    buckets: dict[int, list[tuple[int, float]]] = {}
    for step, loss in per_step:
        bucket = step // interval
        buckets.setdefault(bucket, []).append((step, loss))

    points = []
    for values in buckets.values():
        values.sort()
        points.append(
            LossPoint(
                step=values[-1][0],
                loss=sum(loss for _, loss in values) / len(values),
                count=len(values),
                source="computed_block_avg",
            )
        )
    return sorted(points, key=lambda point: point.step)


def _write_csv(points: list[LossPoint], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["step", "average_loss", "sample_count", "source"])
        for point in points:
            writer.writerow([point.step, f"{point.loss:.10g}", point.count, point.source])


def _plot(points: list[LossPoint], output_path: Path, interval: int, title: str) -> None:
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to draw the loss curve") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot([point.step for point in points], [point.loss for point in points], linewidth=1.6)
    axis.set_title(title)
    axis.set_xlabel("Training step")
    axis.set_ylabel(f"Average loss ({interval}-step window)")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default="/b3-mix07/sppro/permanent/lingao/checkpoints/ftp/ftp1/_logs/daimon_ftp1_lerobot" ,help="A training log file or a directory containing *.log files")
    parser.add_argument("--interval", type=int, default=100, help="Steps per averaging block (default: 100)")
    parser.add_argument("--output", type=Path, default="/b3-mix07/sppro/permanent/lingao/ftp1-policy/ftp1-policy/merge_training_loss", help="Output PNG path")
    parser.add_argument("--csv", type=Path, default=None, help="Output CSV path")
    parser.add_argument("--title", default="FTP1 training loss", help="Plot title")
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be positive")
    try:
        discovered_logs = _discover_logs(args.path)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    if args.path.is_file():
        default_output = args.path.with_name(f"{args.path.stem}_loss.png")
    else:
        default_output = args.path / "merged_training_loss.png"
    output_path = args.output or default_output
    csv_path = args.csv or output_path.with_suffix(".csv")

    # Determine resume order from the actual recorded global steps, not filenames.
    # mtime and filename only break ties for logs with the same step range.
    parsed_logs = []
    ignored_logs = []
    for log_path in discovered_logs:
        logged_averages, per_step = _parse_log(log_path)
        steps = [point.step for point in logged_averages] or [step for step, _ in per_step]
        if not steps:
            ignored_logs.append(log_path)
            continue
        parsed_logs.append(
            (
                min(steps),
                max(steps),
                log_path.stat().st_mtime_ns,
                log_path.name,
                log_path,
                logged_averages,
                per_step,
            )
        )
    parsed_logs.sort(key=lambda item: item[:4])
    if not parsed_logs:
        raise SystemExit(
            "No loss records found in discovered logs. Expected lines like "
            "'Train step=100 ... avg_loss=0.123 current_loss=0.120'."
        )

    # A resumed run can repeat its checkpoint step. Later ranges deliberately
    # replace earlier values for duplicate global steps.
    averaged_by_step: dict[int, LossPoint] = {}
    per_step_by_step: dict[int, float] = {}
    for _, _, _, _, log_path, logged_averages, per_step in parsed_logs:
        for point in logged_averages:
            averaged_by_step[point.step] = LossPoint(
                point.step,
                point.loss,
                point.count,
                f"{point.source}:{log_path.name}",
            )
        per_step_by_step.update(per_step)
    logged_averages = sorted(averaged_by_step.values(), key=lambda point: point.step)
    per_step = sorted(per_step_by_step.items())

    # Current FTP1 logs already report avg_loss once per log_interval. Prefer those
    # values because the intervening individual losses are not persisted to disk.
    points = logged_averages or _block_average(per_step, args.interval)
    if not points:
        raise SystemExit(
            "No loss records found. Expected lines like "
            "'Train step=100 ... avg_loss=0.123 current_loss=0.120'."
        )

    if logged_averages:
        counted_points = []
        previous_step = None
        for point in points:
            if previous_step is None:
                count = 1 if point.step == 0 else min(args.interval, point.step + 1)
            else:
                count = min(args.interval, max(1, point.step - previous_step))
            counted_points.append(LossPoint(point.step, point.loss, count, point.source))
            previous_step = point.step
        points = counted_points

    _write_csv(points, csv_path)
    _plot(points, output_path, args.interval, args.title)

    print(f"Parsed {len(points)} averaged loss points")
    print(f"discovered logs: {len(discovered_logs)}")
    print(f"merged logs with loss records: {len(parsed_logs)}")
    for min_step, max_step, _, _, log_path, _, _ in parsed_logs:
        print(f"  {min_step:>8} -> {max_step:<8} {log_path.name}")
    if ignored_logs:
        print(f"ignored logs without loss records: {len(ignored_logs)}")
    print(f"step range: {points[0].step} -> {points[-1].step}")
    print(f"last average loss: {points[-1].loss:.8g}")
    print(f"plot: {output_path}")
    print(f"csv:  {csv_path}")


if __name__ == "__main__":
    main()

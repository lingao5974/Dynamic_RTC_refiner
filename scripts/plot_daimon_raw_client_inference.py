#!/usr/bin/env python3
"""Replay current Daimon tactile RTC and plot robot/contact trajectories."""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src", _ROOT / "packages/openpi-client/src"):
    sys.path.insert(0, str(_path))

from openpi_client.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

from openpi.daimon_action_layout import DAIMON_STATE_COLUMNS  # noqa: E402
from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices  # noqa: E402

ROBOT_COLUMNS = DAIMON_STATE_COLUMNS
RAW_ROBOT_FILENAME = "robot_change.csv"


def _resolve_episode(data_dir: pathlib.Path, episode: str | None) -> pathlib.Path:
    if (data_dir / RAW_ROBOT_FILENAME).exists():
        return data_dir
    if episode:
        episode_path = pathlib.Path(episode)
        return episode_path if episode_path.is_absolute() else data_dir / episode
    episodes = sorted(path for path in data_dir.iterdir() if path.is_dir() and path.name.startswith("episode_"))
    if not episodes:
        raise FileNotFoundError(f"No episode_* folders found under {data_dir}")
    return episodes[0]


def _plot(
    raw_future: np.ndarray,
    pred_abs: np.ndarray,
    output: pathlib.Path,
    title: str,
    *,
    chunk_starts: list[int] | None = None,
) -> None:
    horizon = min(len(raw_future), len(pred_abs))
    raw_future = raw_future[:horizon]
    pred_abs = pred_abs[:horizon]
    t = np.arange(horizon)

    num_columns = 3
    num_rows = int(np.ceil(len(ROBOT_COLUMNS) / num_columns))
    fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, 3 * num_rows), sharex=True)
    axes_flat = np.asarray(axes).ravel()
    for i, name in enumerate(ROBOT_COLUMNS):
        ax = axes_flat[i]
        ax.plot(t, raw_future[:, i], label="raw", linewidth=1.6)
        ax.plot(t, pred_abs[:, i], label="pred", linewidth=1.3)
        if chunk_starts:
            for start in chunk_starts:
                ax.axvline(start, color="0.75", linewidth=0.6, alpha=0.5)
        ax.set_title(name)
        ax.grid(visible=True, alpha=0.3)
    for ax in axes_flat[len(ROBOT_COLUMNS) :]:
        ax.set_visible(False)
    axes_flat[0].legend(loc="best")
    fig.suptitle(title)
    fig.supxlabel("future step")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_tactile_rtc_episode(args, client, metadata):
    """Replay the tactile-only protocol and plot robot/contact trajectories."""
    import json

    from openpi.daimon_action_layout import get_daimon_contact_layout_indices
    from scripts.eval_daimon_tactile_rtc import compute_metrics
    from scripts.eval_daimon_tactile_rtc import make_raw_dataset
    from scripts.eval_daimon_tactile_rtc import run_chunk
    from scripts.eval_daimon_tactile_rtc import validate_server_metadata

    validate_server_metadata(metadata)
    episode = _resolve_episode(pathlib.Path(args.data_dir), args.episode)
    single_arm = int(metadata["single_arm_action_rep_dim"])
    dataset = make_raw_dataset(
        episode,
        image_size=int(metadata.get("image_size", args.image_size)),
        single_arm=single_arm,
        reserved=int(metadata["reserved_action_dim"]),
        delay=args.rtc_delay_steps,
        prompt=args.prompt or "Manipulate the chip using visual and tactile feedback.",
    )
    if args.chunk_stride < 1 or args.rtc_delay_steps < 0:
        raise ValueError("chunk_stride must be positive and rtc_delay_steps non-negative")
    starts = [args.sample_index] if args.sample_index is not None else list(range(0, len(dataset), args.chunk_stride))
    if args.max_chunks > 0:
        starts = starts[: args.max_chunks]
    raw, predicted, contact_truth, contact_prediction = [], [], [], []
    for start in starts:
        if not 0 <= start < len(dataset):
            raise ValueError(f"sample_index {start} is outside the episode")
        result, sample, timings, real_steps = run_chunk(
            client,
            dataset,
            start,
            update_steps=args.tactile_update_steps,
            delay=args.rtc_delay_steps,
        )
        joints, gripper = get_daimon_ftp1_layout_indices(single_arm, arm_side="left")
        slots = [*joints, *gripper]
        raw.append(sample["actions"][:real_steps, slots] + sample["state"][:, slots])
        predicted.append(result["joint_gripper_actions"][:real_steps])
        contact_truth.append(sample["actions"][:real_steps, get_daimon_contact_layout_indices(metadata["action_dim"])])
        contact_prediction.append(result["contact_probabilities"][:real_steps])
        metrics = compute_metrics(result, sample, single_arm_action_rep_dim=single_arm, real_steps=real_steps)
        print(json.dumps({"chunk_start": start, "metrics": metrics, "timings": timings}))
    if not raw:
        raise ValueError("No chunks selected")
    output = pathlib.Path(args.output)
    _plot(np.concatenate(raw), np.concatenate(predicted), output, f"Tactile RTC: {episode.name}")
    truth, probability = np.concatenate(contact_truth), np.concatenate(contact_prediction)
    figure, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    for side, axis in enumerate(axes):
        axis.plot(truth[:, side], label="recorded contact")
        axis.plot(probability[:, side], label="predicted contact")
        axis.set_title(("left_contact", "right_contact")[side])
        axis.legend()
    figure.tight_layout()
    figure.savefig(output.with_name(output.stem + "_contact" + output.suffix), dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="/workspace/mnt/lingao/data/sl_tactile/sl_tactile/test_chip")
    parser.add_argument("--episode")
    parser.add_argument("--sample_index", type=int)
    parser.add_argument("--chunk_stride", type=int, default=30)
    parser.add_argument("--max_chunks", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tactile_update_steps", type=int, nargs="*", default=[10, 20])
    parser.add_argument("--rtc_delay_steps", type=int, default=3)
    parser.add_argument("--output", default="daimon_raw_client_inference.png")
    args = parser.parse_args()
    client = WebsocketClientPolicy(host=args.host, port=args.port)
    _plot_tactile_rtc_episode(args, client, client.get_server_metadata())


if __name__ == "__main__":
    main()

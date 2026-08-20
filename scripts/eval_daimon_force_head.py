#!/usr/bin/env python3
"""Evaluate the legacy auxiliary Daimon tactile force head.

The current Daimon policy does not predict force in the main action vector.
This evaluator remains available only for legacy auxiliary xyz-head checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src", _REPO_ROOT / "packages" / "openpi-client" / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)


FORCE_KEYS = ("left_left_defm", "left_right_defm")
FORCE_LABELS = {"left_left_defm": "left", "left_right_defm": "right"}
AXES = ("fx", "fy", "fz")


def _select_indices(dataset_size: int, num_samples: int, requested: list[int] | None, seed: int) -> list[int]:
    if requested:
        indices = [int(index) for index in requested]
        invalid = [index for index in indices if index < 0 or index >= dataset_size]
        if invalid:
            raise IndexError(f"Sample indices outside [0, {dataset_size}): {invalid}")
        return indices
    count = min(max(1, int(num_samples)), dataset_size)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(dataset_size, size=count, replace=False).tolist())


def _force_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return {
        "mae": np.mean(np.abs(error), axis=0).tolist(),
        "rmse": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
        "overall_mae": float(np.mean(np.abs(error))),
        "overall_rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


def _make_dataset_config(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        repo_id=args.repo_id,
        assets_dirs=pathlib.Path(args.assets_base_dir) / "ftp1",
        data_dir=args.data_dir,
        lerobot_data_dir=args.data_dir,
        data_dirs=[],
        image_size=args.image_size,
        tactile_history_frames=args.tactile_history_frames,
        tactile_modality=args.tactile_modality,
        tactile_sensor_name=args.tactile_sensor_name,
        current_subframe=args.current_subframe,
        max_episode_cache_size=args.max_episode_cache_size,
        daimon_video_backend=args.daimon_video_backend,
        lerobot_video_tolerance_s=args.lerobot_video_tolerance_s,
        lerobot_video_backend=args.lerobot_video_backend or None,
        prompt="",
        single_arm_action_rep_dim=args.single_arm_action_rep_dim,
        reserved_action_dim=args.reserved_action_dim,
        proprioception_joint_rep="abs",
        action_joint_rep="relative",
        use_val_dataset=True,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


def _plot_first_sample(rows: list[dict], output_path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    first_index = rows[0]["sample_index"]
    sample_rows = [row for row in rows if row["sample_index"] == first_index]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for side_index, side in enumerate(("left", "right")):
        side_rows = [row for row in sample_rows if row["side"] == side]
        history = [row["history_offset"] for row in side_rows]
        for axis_index, axis_name in enumerate(AXES):
            axis = axes[side_index, axis_index]
            axis.plot(history, [row[f"true_{axis_name}"] for row in side_rows], "o-", label="true")
            axis.plot(history, [row[f"pred_{axis_name}"] for row in side_rows], "s--", label="pred")
            axis.set_title(f"{side} {axis_name}")
            axis.grid(alpha=0.3)
            if side_index == 1:
                axis.set_xlabel("history offset")
            if axis_index == 0:
                axis.set_ylabel("force")
            axis.legend()
    figure.suptitle(f"Daimon force-head prediction, sample {first_index}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _plot_episode(rows: list[dict], output_path: pathlib.Path) -> None:
    """Plot the current force frame across one complete episode."""
    import matplotlib.pyplot as plt

    current_rows = [row for row in rows if row["history_offset"] == 0]
    figure, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
    for side_index, side in enumerate(("left", "right")):
        side_rows = [row for row in current_rows if row["side"] == side]
        frames = [row["frame_index"] for row in side_rows]
        for axis_index, axis_name in enumerate(AXES):
            axis = axes[side_index, axis_index]
            axis.plot(frames, [row[f"true_{axis_name}"] for row in side_rows], label="true", linewidth=1.5)
            axis.plot(frames, [row[f"pred_{axis_name}"] for row in side_rows], label="pred", linewidth=1.2)
            axis.set_title(f"{side} {axis_name}")
            axis.grid(alpha=0.3)
            if side_index == 1:
                axis.set_xlabel("episode frame (30 Hz)")
            if axis_index == 0:
                axis.set_ylabel("force")
            axis.legend()
    episode_index = current_rows[0]["episode_index"]
    figure.suptitle(f"Daimon force-head prediction, complete episode {episode_index}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Legacy auxiliary force-head evaluator. Current Daimon checkpoints predict "
            "force in the main action vector and should use plot_daimon_raw_client_inference.py."
        )
    )
    parser.add_argument("--checkpoint-dir", required=True, help="Checkpoint step directory or its parent.")
    parser.add_argument("--data-dir", default="/home/iflytek/work/tactile_lerobot/lerobot_dataset")
    parser.add_argument("--assets-base-dir", default="/home/iflytek/work/tactile_lerobot/assets")
    parser.add_argument("--repo-id", default="daimon_joint_gripper_relative_force_fz_abs_w01")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--indices", type=int, nargs="*", default=None, help="Explicit dataset sample indices.")
    parser.add_argument("--episode-index", type=int, default=None, help="Evaluate every frame of one split episode.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("force_head_eval"))
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--tactile-history-frames", type=int, default=9)
    parser.add_argument("--tactile-modality", default="defm")
    parser.add_argument("--tactile-sensor-name", default="daimon")
    parser.add_argument("--current-subframe", type=int, default=0)
    parser.add_argument("--single-arm-action-rep-dim", type=int, default=48)
    parser.add_argument("--reserved-action-dim", type=int, default=15)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--max-episode-cache-size", type=int, default=1)
    parser.add_argument(
        "--daimon-video-backend",
        choices=("auto", "episode_cache", "lerobot"),
        default="lerobot",
        help="auto uses episode_cache for a whole episode and lerobot otherwise.",
    )
    parser.add_argument("--lerobot-video-backend", default="pyav")
    parser.add_argument("--lerobot-video-tolerance-s", type=float, default=0.02)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.tactile_history_frames != 9:
        raise ValueError("This Force Head evaluation expects --tactile-history-frames=9")
    if args.episode_index is not None and args.indices:
        raise ValueError("--episode-index and --indices are mutually exclusive")
    if args.daimon_video_backend == "auto":
        args.daimon_video_backend = "episode_cache" if args.episode_index is not None else "lerobot"

    # Keep heavyweight model imports lazy so --help and utility tests do not require CUDA/Transformers startup.
    import torch

    from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset
    from openpi.normalization import apply_norm_stats
    from scripts.zarr_train_ftp1_utils import load_ftp1_model

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data_config = _make_dataset_config(args)
    tactile_config_path = pathlib.Path(data_config.assets_dirs) / args.repo_id / "tactile_input_config.json"
    if not tactile_config_path.exists():
        raise FileNotFoundError(f"Tactile input config not found: {tactile_config_path}")

    model, model_config, checkpoint_dir = load_ftp1_model(
        pathlib.Path(args.checkpoint_dir),
        tactile_input_config_file=str(tactile_config_path),
        device=device,
        load_hpt_tokenizers_strict=True,
    )
    if not getattr(model_config, "use_tactile_force_head", False) or model.tactile_force_head is None:
        raise ValueError(
            "Checkpoint has no legacy auxiliary tactile Force Head. "
            "Current Daimon checkpoints predict force through action slots 105..110; "
            "evaluate them with scripts/plot_daimon_raw_client_inference.py. "
            f"Checkpoint: {checkpoint_dir}"
        )
    if int(model_config.tactile_force_dim) != 3:
        raise ValueError(f"Expected a three-axis Force Head, got tactile_force_dim={model_config.tactile_force_dim}")
    model.eval()

    dataset = DaimonLeRobotDataset(data_config, action_horizon=model_config.action_horizon, split=args.split)
    dataset.load_norm_stats("all", False, "zscore")
    force_stats = (dataset.norm_stats or {}).get("params", {}).get("tactile_force")
    if not force_stats:
        raise ValueError(
            "Norm stats contain no legacy tactile_force entry. Current Daimon normalization stores "
            "force in action slots 105..110; use scripts/plot_daimon_raw_client_inference.py."
        )

    if args.episode_index is not None:
        if args.episode_index < 0 or args.episode_index >= dataset.n_episodes:
            raise IndexError(f"Episode index outside [0, {dataset.n_episodes}): {args.episode_index}")
        episode_start = int(dataset.episode_starts[args.episode_index])
        episode_length = int(dataset.episode_infos[args.episode_index].length_30hz)
        indices = list(range(episode_start, episode_start + episode_length))
    else:
        indices = _select_indices(len(dataset), args.num_samples, args.indices, args.seed)
    all_prediction = {key: [] for key in FORCE_KEYS}
    all_target = {key: [] for key in FORCE_KEYS}
    csv_rows: list[dict] = []
    normalized_loss_sum = 0.0

    for batch_start in range(0, len(indices), args.batch_size):
        batch_indices = indices[batch_start : batch_start + args.batch_size]
        samples = [dataset[index] for index in batch_indices]
        tactiles = {
            key: torch.as_tensor(np.stack([sample["tactile"][key] for sample in samples]), device=device)
            for key in FORCE_KEYS
        }
        function_areas = {
            key: torch.as_tensor(
                np.stack([sample["tactile_function_area"][key] for sample in samples]),
                dtype=torch.long,
                device=device,
            )
            for key in FORCE_KEYS
        }
        tactile_sensors = {
            key: [sample["tactile_sensor"][key] for sample in samples]
            for key in FORCE_KEYS
        }
        force_targets = {
            key: torch.as_tensor(
                np.stack([sample["tactile_force"][key] for sample in samples]),
                dtype=torch.float32,
                device=device,
            )
            for key in FORCE_KEYS
        }

        with torch.inference_mode():
            tactile_embs, tactile_masks = model.embed_tactile(tactiles, function_areas, tactile_sensors)
            force_loss, prediction_grid = model._compute_tactile_force_loss(
                tactile_embs,
                tactile_masks,
                force_targets,
                function_areas,
            )
        normalized_loss_sum += float(force_loss) * len(samples)

        prediction_normalized = {}
        target_normalized = {}
        for key in FORCE_KEYS:
            target_normalized[key] = force_targets[key].cpu().numpy()
            areas = function_areas[key]
            prediction_normalized[key] = np.stack(
                [prediction_grid[b, :, areas[b], :].cpu().numpy() for b in range(len(samples))],
                axis=0,
            )

        prediction_raw = apply_norm_stats(
            {"tactile_force": prediction_normalized},
            dataset.norm_stats,
            unnormalize=True,
            use_keys=["tactile_force"],
        )["tactile_force"]
        target_raw = apply_norm_stats(
            {"tactile_force": target_normalized},
            dataset.norm_stats,
            unnormalize=True,
            use_keys=["tactile_force"],
        )["tactile_force"]

        for key in FORCE_KEYS:
            all_prediction[key].append(prediction_raw[key].reshape(-1, 3))
            all_target[key].append(target_raw[key].reshape(-1, 3))
            for batch_index, sample_index in enumerate(batch_indices):
                episode_index, frame_index = dataset._global_to_episode_frame(sample_index)
                history_frames = prediction_raw[key].shape[1]
                for history_index in range(history_frames):
                    pred = prediction_raw[key][batch_index, history_index, 0]
                    true = target_raw[key][batch_index, history_index, 0]
                    csv_rows.append(
                        {
                            "sample_index": sample_index,
                            "episode_index": episode_index,
                            "frame_index": frame_index,
                            "side": FORCE_LABELS[key],
                            "history_offset": history_index - history_frames + 1,
                            **{f"true_{axis}": float(true[i]) for i, axis in enumerate(AXES)},
                            **{f"pred_{axis}": float(pred[i]) for i, axis in enumerate(AXES)},
                        }
                    )

    metrics = {
        "checkpoint": str(checkpoint_dir),
        "split": args.split,
        "sample_count": len(indices),
        "indices": indices,
        "episode_index": args.episode_index,
        "normalized_smooth_l1": normalized_loss_sum / len(indices),
        "sides": {},
    }
    for key in FORCE_KEYS:
        prediction = np.concatenate(all_prediction[key], axis=0)
        target = np.concatenate(all_target[key], axis=0)
        metrics["sides"][FORCE_LABELS[key]] = _force_metrics(prediction, target)
    combined_prediction = np.concatenate([np.concatenate(all_prediction[key], axis=0) for key in FORCE_KEYS])
    combined_target = np.concatenate([np.concatenate(all_target[key], axis=0) for key in FORCE_KEYS])
    metrics["combined"] = _force_metrics(combined_prediction, combined_target)
    if args.episode_index is not None:
        current_metrics = {"sides": {}}
        current_predictions = []
        current_targets = []
        for side in ("left", "right"):
            side_rows = [
                row for row in csv_rows if row["side"] == side and row["history_offset"] == 0
            ]
            prediction = np.asarray([[row[f"pred_{axis}"] for axis in AXES] for row in side_rows])
            target = np.asarray([[row[f"true_{axis}"] for axis in AXES] for row in side_rows])
            current_metrics["sides"][side] = _force_metrics(prediction, target)
            current_predictions.append(prediction)
            current_targets.append(target)
        current_metrics["combined"] = _force_metrics(
            np.concatenate(current_predictions, axis=0),
            np.concatenate(current_targets, axis=0),
        )
        metrics["episode_current_frame"] = current_metrics

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "force_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    metrics_path = args.output_dir / "force_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_path = args.output_dir / (
        "force_episode_curve.png" if args.episode_index is not None else "force_prediction_curve.png"
    )
    if args.plot:
        if args.episode_index is not None:
            _plot_episode(csv_rows, plot_path)
        else:
            _plot_first_sample(csv_rows, plot_path)

    print(f"Checkpoint: {checkpoint_dir}")
    if args.episode_index is not None:
        print(f"Evaluated complete {args.split} episode {args.episode_index}: {len(indices)} samples")
    else:
        print(f"Evaluated {len(indices)} {args.split} samples")
    print(f"Compared {len(indices) * 9 * 2} aligned force frames")
    print(f"Normalized Smooth-L1: {metrics['normalized_smooth_l1']:.6f}")
    for side in ("left", "right"):
        side_metrics = metrics["sides"][side]
        print(
            f"{side:>5} MAE  fx/fy/fz={np.asarray(side_metrics['mae']).round(6).tolist()} "
            f"overall={side_metrics['overall_mae']:.6f}"
        )
        print(
            f"{side:>5} RMSE fx/fy/fz={np.asarray(side_metrics['rmse']).round(6).tolist()} "
            f"overall={side_metrics['overall_rmse']:.6f}"
        )
    if args.episode_index is not None:
        current = metrics["episode_current_frame"]["combined"]
        print(
            "Episode current-frame combined: "
            f"MAE={current['overall_mae']:.6f}, RMSE={current['overall_rmse']:.6f}"
        )
    print(f"CSV: {csv_path}")
    print(f"Metrics: {metrics_path}")
    if args.plot:
        print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()

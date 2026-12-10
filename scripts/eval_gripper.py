#!/usr/bin/env python3
"""Sequential 90Hz offline replay for the frozen-VLM tactile delta corrector."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import csv
from datetime import UTC
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from openpi.dataset_vlm_tactile_gripper import ChunkPixelStore
from openpi.dataset_vlm_tactile_gripper import VLMGripperDataset
from openpi.dataset_vlm_tactile_gripper import atomic_json
from openpi.dataset_vlm_tactile_gripper import chunk_start
from openpi.dataset_vlm_tactile_gripper import discover_native_episodes
from openpi.dataset_vlm_tactile_gripper import prepare_phase_pixels
from openpi.gripper_training import autocast_context
from openpi.models_pytorch.tactile_gripper_delta import load_tactile_gripper_delta_with_metadata
from openpi.vlm_tactile_features import DEFAULT_TOKENIZER
from openpi.vlm_tactile_features import VLMFeatureTable
from openpi.vlm_tactile_features import checkpoint_signature
from openpi.vlm_tactile_features import prepare_vlm_cache
from scripts.train_gripper import summarize_phase_rows
from scripts.vlm_tactile_gripper_video import VIDEO_LAYOUT
from scripts.vlm_tactile_gripper_video import write_video


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--split", choices=("val", "train", "all"), default="val")
    parser.add_argument("--episode", action="append", help="Dataset/episode_ID or unambiguous episode_ID")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Rebuild videos from an existing output-dir CSV without model inference",
    )
    args = parser.parse_args(argv)
    if min(args.batch_size, args.cpu_threads) < 1 or (args.max_episodes is not None and args.max_episodes < 1):
        parser.error("Invalid batch/episode/thread count")
    if args.render_only and (args.output_dir is None or args.no_video):
        parser.error("--render-only requires --output-dir and cannot be combined with --no-video")
    return args


def plot_rows(rows, path):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt

    times = np.array([r["time_seconds"] for r in rows])
    true = np.array([r["target_delta"] for r in rows])
    predicted = np.array([np.nan if r["pred_delta"] is None else r["pred_delta"] for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(times, true, label="Recorded native 90Hz delta", color="tab:green")
    axes[0].plot(times, predicted, label="Predicted eligible phases", color="tab:orange")
    axes[0].set_ylabel("Delta position")
    axes[1].plot(times, np.abs(predicted - true), label="Absolute delta error")
    axes[1].set_ylabel("Absolute error")
    positions = np.array([r["current_pos"] for r in rows])
    axes[2].plot(times, positions + true, label="Recorded next position", color="tab:green")
    axes[2].plot(times, positions + predicted, label="One-step target", color="tab:orange")
    axes[2].set_ylabel("Original position unit")
    axes[2].set_xlabel("Episode time (seconds), 90Hz")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(rows[0]["episode"] + " | recorded observations; unscored phases have no prediction")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render_saved_videos(args):
    """Replay committed predictions on the same timeline without loading model weights."""
    from openpi.workspace_paths import physical_path

    output = physical_path(args.output_dir)
    summary = json.loads((output / "summary.json").read_text())
    training = json.loads((physical_path(summary["checkpoint"]).parent / "train_config.json").read_text())
    config = summary.get("evaluation_config", {})
    groups = {}
    with (output / "predictions.csv").open(newline="") as stream:
        for saved in csv.DictReader(stream):
            row = dict(saved)
            row["native_frame"] = int(saved["native_frame"])
            for key in ("time_seconds", "target_delta", "current_pos"):
                row[key] = float(saved[key])
            row["pred_delta"] = float(saved["pred_delta"]) if saved["pred_delta"] else None
            groups.setdefault(row["episode"], []).append(row)
    names = list(groups)
    if args.episode:
        names = []
        for name in args.episode:
            matches = [key for key in groups if key == name or key.split("/")[-1] == name]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous saved episode: {name}")
            names.append(matches[0])
        names = list(dict.fromkeys(names))
    if args.max_episodes:
        names = names[: args.max_episodes]
    if not names:
        raise ValueError("No saved predictions to render")
    episodes = discover_native_episodes(
        args.data_dir or Path(config.get("data_dir", training["data_dir"])),
        near_seconds=training["near_contact_seconds"],
        closing_epsilon=training["closing_epsilon"],
        stable_frames=training["stable_contact_frames"],
        limit=training.get("limit_episodes") if args.data_dir is None else None,
        data_dirs=config.get("data_dirs", training.get("data_dirs")) if args.data_dir is None else None,
    )
    available = {ep.key: ep for ep in episodes}
    # Older reports keep signatures in the training manifest rather than each report.
    manifest = json.loads((Path(summary["checkpoint"]).parent / "data_manifest.json").read_text())
    saved_sources = {ep["episode"]: ep["signature"] for ep in manifest["episodes"]}
    cache = args.cache_dir or Path(config.get("cache_dir", training["cache_dir"]))
    store = ChunkPixelStore(cache / "pixels", training["image_size"])
    for index, name in enumerate(names, 1):
        episode = available[name]
        report = next(ep for ep in summary["episodes"] if ep["episode"] == name)
        expected = report.get("signature")
        if expected is None and report.get("source_signature_matches", False):
            expected = saved_sources.get(name)
        if expected is not None and expected != episode.signature:
            raise ValueError(f"Source changed since evaluation: {name}")
        rows = groups[name]
        if any(
            not 0 <= row["native_frame"] < len(episode.deltas)
            or abs(float(episode.deltas[row["native_frame"]]) - row["target_delta"]) > 1e-10
            for row in rows
        ):
            raise ValueError(f"Recorded labels changed since evaluation: {name}")
        destination = output / name.replace("/", "__") / "comparison.mp4"
        logging.info("Rendering saved predictions %d/%d: %s", index, len(names), destination)
        write_video(episode, rows, store, destination, overwrite=True)
        summary.setdefault("video_layouts", {})[name] = VIDEO_LAYOUT
    atomic_json(output / "summary.json", summary)
    print(f"Updated videos: {output}")
    return summary


def run_evaluation(args, *, extractor_factory=None):
    from openpi.workspace_paths import physical_path

    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, physical_path(value))
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    if args.render_only:
        return render_saved_videos(args)
    checkpoint = args.checkpoint / "best.pt" if args.checkpoint.is_dir() else args.checkpoint
    training = json.loads((checkpoint.parent / "train_config.json").read_text())
    manifest = json.loads((checkpoint.parent / "data_manifest.json").read_text())
    requested = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device("cpu" if requested == "auto" else requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Evaluation supports CPU or CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; use --device cpu --precision fp32 for a CPU check")
        torch.cuda.set_device(device)
    precision = (
        args.precision if args.precision != "auto" else (training["precision"] if device.type == "cuda" else "fp32")
    )
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU evaluation requires fp32")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU does not support BF16; choose --precision fp32")
    model, metadata = load_tactile_gripper_delta_with_metadata(checkpoint, device=device)
    logging.info(
        "Loaded %s | epoch=%s | device=%s | precision=%s", checkpoint, metadata.get("epoch"), device, precision
    )
    if not model.config.vlm_embed_dim:
        raise ValueError("Use a VLM-conditioned checkpoint")
    episodes = discover_native_episodes(
        args.data_dir or Path(training["data_dir"]),
        near_seconds=training["near_contact_seconds"],
        closing_epsilon=training["closing_epsilon"],
        stable_frames=training["stable_contact_frames"],
        limit=training.get("limit_episodes") if args.data_dir is None else None,
        data_dirs=training.get("data_dirs") if args.data_dir is None else None,
    )
    available = {ep.key: ep for ep in episodes}
    if args.episode:
        names = []
        for requested in args.episode:
            matches = [key for key in available if key == requested or key.split("/")[-1] == requested]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous episode: {requested}")
            names.append(matches[0])
    else:
        names = list(available) if args.split == "all" else manifest["splits"][args.split]
    if args.max_episodes:
        names = names[: args.max_episodes]
    names = list(dict.fromkeys(names))
    missing = [name for name in names if name not in available]
    if missing or not names:
        raise ValueError(f"Empty selection or missing episodes: {missing}; use --episode NAME or --split all")
    selected = [available[name] for name in names]
    logging.info("Selected %d episode(s), selection=%s", len(selected), "explicit" if args.episode else args.split)
    saved = {record["episode"]: record["signature"] for record in manifest["episodes"]}
    if not args.episode and args.split != "all" and any(saved.get(ep.key) != ep.signature for ep in selected):
        raise ValueError("Saved split source data changed; select explicit episodes or --split all for external data")
    output = args.output_dir or checkpoint.parent / ("eval_vlm90_" + datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f"))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty evaluation output directory")
    output.mkdir(parents=True, exist_ok=True)
    logging.info("Writing evaluation artifacts to %s", output)
    cache = args.cache_dir or Path(training["cache_dir"])
    store = ChunkPixelStore(cache / "pixels", model.config.image_size)
    prepare_phase_pixels(selected, store, workers=1)
    features_meta = metadata["vlm_conditioning"]
    from openpi.workspace_paths import physical_path

    feature_file = physical_path(features_meta["feature_file"])
    needed = {(ep.key, chunk_start(t)) for ep in selected for t in np.flatnonzero(ep.phase >= 0)}
    features = None
    if feature_file.is_file():
        cached = json.loads((feature_file.parent / "manifest.json").read_text())
        if cached["signature"] != features_meta["signature"]:
            raise ValueError("Cached VLM features differ from checkpoint metadata")
        source_signatures = dict(cached["contract"]["episodes"])
        keys = [tuple(key) for key in cached["contract"]["keys"]]
        if needed.issubset(set(keys)) and all(source_signatures.get(ep.key) == ep.signature for ep in selected):
            features = VLMFeatureTable(feature_file, keys, model.config.vlm_embed_dim, features_meta)
            logging.info("Reusing cached VLM features for %d selected chunks", len(needed))
    if features is None and needed:
        logging.info("Extracting VLM-only features for %d selected chunks", len(needed))
        old_identity = features_meta["vlm"]
        actual = checkpoint_signature(
            Path(old_identity["checkpoint"]), Path(training.get("tokenizer_path", DEFAULT_TOKENIZER))
        )
        if actual != old_identity:
            raise ValueError("Frozen VLM weights/tokenizer differ from training")
        features = prepare_vlm_cache(
            selected,
            cache / "vlm",
            actual,
            width=model.config.vlm_embed_dim,
            device=str(device),
            tokenizer_path=Path(training.get("tokenizer_path", DEFAULT_TOKENIZER)),
            extractor_factory=extractor_factory,
        )
    all_rows, reports = [], []
    for episode_index, episode in enumerate(selected, 1):
        logging.info(
            "Episode %d/%d: %s | native_frames=%d | scored_pairs=%d",
            episode_index,
            len(selected),
            episode.key,
            episode.length,
            int((episode.phase >= 0).sum()),
        )
        lookup = {}
        if np.any(episode.phase >= 0):
            dataset = VLMGripperDataset(
                [episode],
                store,
                features,
                delta_scale=model.config.delta_scale,
                moving_epsilon=training["moving_epsilon"],
            )
            predictions = []
            with torch.inference_mode():
                for batch in DataLoader(dataset, batch_size=args.batch_size, shuffle=False):
                    with autocast_context(device, precision):
                        result = model(
                            batch["left"].to(device),
                            batch["right"].to(device),
                            vlm_features=batch["vlm_features"].to(device),
                        )
                    predictions.extend((result.float().cpu().flatten() / model.config.delta_scale).tolist())
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions")
            lookup = {t: value for (_, t), value in zip(dataset.samples, predictions, strict=True)}
        rows = []
        for t, target in enumerate(episode.deltas):
            predicted = lookup.get(t)
            phase = int(episode.phase[t])
            rows.append(
                {
                    "episode": episode.key,
                    "native_frame": t,
                    "time_seconds": t / 90,
                    "chunk_anchor_30hz": chunk_start(t),
                    "phase": phase,
                    "phase_name": {0: "approaching", 1: "contact", -1: "excluded"}[phase],
                    "current_pos": float(episode.positions[t]),
                    "target_delta": float(target),
                    "pred_delta": predicted,
                    "target_next_pos": float(episode.positions[t + 1]),
                    "pred_next_pos": None if predicted is None else float(episode.positions[t]) + predicted,
                    "delta_error": None if predicted is None else predicted - float(target),
                    "abs_delta_error": None if predicted is None else abs(predicted - float(target)),
                    "contact_left": int(episode.contacts[t, 0]),
                    "contact_right": int(episode.contacts[t, 1]),
                    "eligible_for_metrics": predicted is not None,
                }
            )
        report = {
            "episode": episode.key,
            "metrics": summarize_phase_rows(
                rows, moving_epsilon=training["moving_epsilon"], motion_threshold=training["motion_threshold"]
            ),
            "source_signature_matches": saved.get(episode.key) == episode.signature,
            "signature": episode.signature,
        }
        destination = output / episode.key.replace("/", "__")
        destination.mkdir()
        atomic_json(destination / "metrics.json", report)
        plot_rows(rows, destination / "comparison.png")
        if not args.no_video:
            logging.info("Rendering 90fps tactile comparison video: %s", destination / "comparison.mp4")
            write_video(episode, rows, store, destination / "comparison.mp4")
        logging.info("Episode metrics: %s", json.dumps(report["metrics"], allow_nan=False))
        all_rows.extend(rows)
        reports.append(report)
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_metadata": metadata,
        "sample_rate_hz": 90,
        "selection": "explicit" if args.episode else args.split,
        "episodes": reports,
        "metrics": summarize_phase_rows(
            all_rows, moving_epsilon=training["moving_epsilon"], motion_threshold=training["motion_threshold"]
        ),
        "network_inputs": ["vlm_features", "left_defm_change", "right_defm_change"],
        "offline_one_step_only": True,
        "video_layouts": {ep.key: VIDEO_LAYOUT for ep in selected} if not args.no_video else {},
        "evaluation_config": {
            "device": str(device),
            "precision": precision,
            "batch_size": args.batch_size,
            "data_dir": str(args.data_dir or training["data_dir"]),
            "data_dirs": training.get("data_dirs") if args.data_dir is None else None,
            "cache_dir": str(cache),
            "split": args.split,
            "episode_names": names,
            "max_episodes": args.max_episodes,
            "video": not args.no_video,
        },
    }
    atomic_json(output / "summary.json", summary)
    logging.info("Overall metrics: %s", json.dumps(summary["metrics"], allow_nan=False))
    print(f"Results: {output}")
    return summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    run_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()

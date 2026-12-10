#!/usr/bin/env python3
"""Train native 90Hz gripper deltas from frozen chunk VLM + current defm_change."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import contextlib
import dataclasses
from datetime import UTC
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENPI_DATA_HOME", str(Path.home() / ".cache/openpi"))
ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

import cv2
import torch
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn import functional as F  # noqa: N812
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data import Subset

from openpi.dataset_vlm_tactile_gripper import SAMPLE_CONTRACT
from openpi.dataset_vlm_tactile_gripper import BalancedContactBatchSampler
from openpi.dataset_vlm_tactile_gripper import ChunkPixelStore
from openpi.dataset_vlm_tactile_gripper import VLMGripperDataset
from openpi.dataset_vlm_tactile_gripper import atomic_json
from openpi.dataset_vlm_tactile_gripper import digest_json
from openpi.dataset_vlm_tactile_gripper import discover_native_episodes
from openpi.dataset_vlm_tactile_gripper import prepare_phase_pixels
from openpi.dataset_vlm_tactile_gripper import split_episode_keys
from openpi.gripper_training import atomic_save
from openpi.gripper_training import autocast_context
from openpi.gripper_training import backward_and_step
from openpi.gripper_training import compute_metrics
from openpi.vlm_gripper_distributed import DistributedContactBatchSampler
from openpi.vlm_gripper_distributed import DistributedRun
from openpi.vlm_tactile_features import DEFAULT_TOKENIZER
from openpi.vlm_tactile_features import DEFAULT_VTLA_CHECKPOINT
from openpi.vlm_tactile_features import checkpoint_signature
from openpi.vlm_tactile_features import merge_vlm_caches
from openpi.vlm_tactile_features import prepare_vlm_cache
from openpi.vlm_tactile_features import vlm_cache_complete
from openpi.vlm_tactile_features import vlm_cache_spec
from openpi.workspace_paths import logical_path
from openpi.workspace_paths import physical_path

_TRAINING_STATE = {"stage": "startup"}


def mark_stage(name):
    _TRAINING_STATE["stage"] = name
    logging.info(
        "Stage=%s | rank=%s local_rank=%s", name, os.environ.get("RANK", "0"), os.environ.get("LOCAL_RANK", "0")
    )


def diagnostic_directory(args):
    default = str(args.output_dir.expanduser().resolve()) + ".logs"
    return Path(os.environ.get("GRIPPER_TRAIN_LOG_DIR", default)).expanduser().resolve()


def save_failure(args, error):
    """Write the originating exception before distributed cleanup can obscure it."""
    directory = diagnostic_directory(args)
    directory.mkdir(parents=True, exist_ok=True)
    rank = os.environ.get("RANK", "0")
    payload = {
        "time_utc": datetime.now(UTC).isoformat(),
        "pid": os.getpid(),
        "rank": int(rank),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "stage": _TRAINING_STATE["stage"],
        "exception_type": type(error).__name__,
        "message": str(error),
        "traceback": traceback.format_exc(),
        "output_dir": str(args.output_dir.resolve()),
        "python": sys.version,
        "torch": str(torch.__version__),
        "environment": {
            name: os.environ[name]
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "NCCL_SOCKET_IFNAME",
                "NCCL_IB_DISABLE",
                "NCCL_P2P_DISABLE",
                "TORCH_DISTRIBUTED_DEBUG",
                "MASTER_ADDR",
                "MASTER_PORT",
            )
            if name in os.environ
        },
    }
    destination = directory / f"error_rank{rank}_pid{os.getpid()}.json"
    atomic_json(destination, payload)
    logging.error("Original exception saved to %s", destination)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--data-dirs", nargs="+", help="Explicit LeRobot roots; overrides discovery under --data-dir")
    parser.add_argument("--vtla-checkpoint", type=Path, default=DEFAULT_VTLA_CHECKPOINT)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/gripper"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--vlm-device", help="Defaults to the training device, used only during feature preparation")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    for flag, default in (
        ("epochs", 100),
        ("batch-size", 32),
        ("num-workers", 0),
        ("cache-workers", 4),
        ("cpu-threads", 8),
        ("vlm-batch-size", 4),
        ("chunks-per-phase", 4),
        ("seed", 42),
        ("image-size", 224),
        ("patch-size", 16),
        ("embed-dim", 768),
        ("num-heads", 12),
        ("encoder-depth", 3),
        ("trunk-depth", 9),
        ("vlm-projection-dim", 768),
        ("stable-contact-frames", 1),
    ):
        parser.add_argument(
            "--" + flag,
            type=int,
            default=default,
            help="Global batch across all ranks" if flag == "batch-size" else None,
        )
    for flag, default in (
        ("learning-rate", 1e-4),
        ("weight-decay", 1e-4),
        ("delta-scale", 1000.0),
        ("loss-beta", 0.1),
        ("grad-clip", 1.0),
        ("dropout", 0.1),
        ("val-fraction", 0.02),
        ("near-contact-seconds", 0.3),
        ("closing-epsilon", 1e-8),
        ("moving-epsilon", 1e-8),
        ("motion-threshold", 5e-5),
    ):
        parser.add_argument("--" + flag, type=float, default=default)
    parser.add_argument("--head-dims", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--limit-episodes", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Inspect phase/split metadata without VLM inference or video decoding",
    )
    args = parser.parse_args(argv)
    if args.data_dirs is not None:
        args.data_dirs = sorted(str(physical_path(path)) for path in args.data_dirs)
    for name in ("data_dir", "vtla_checkpoint", "tokenizer_path", "output_dir", "cache_dir"):
        setattr(args, name, physical_path(getattr(args, name)))
    if args.resume and args.prepare_only:
        parser.error("Choose resume or prepare-only, not both")
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("batch-size must be even and >=2")
    if (
        min(
            args.epochs,
            args.cache_workers,
            args.cpu_threads,
            args.vlm_batch_size,
            args.chunks_per_phase,
            args.stable_contact_frames,
        )
        < 1
        or args.num_workers < 0
    ):
        parser.error("Invalid worker/batch/epoch count")
    for name in ("learning_rate", "delta_scale", "loss_beta", "grad_clip", "near_contact_seconds", "motion_threshold"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"Invalid {name}")
    for name in ("weight_decay", "closing_epsilon", "moving_epsilon"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"Invalid {name}")
    if not 0 < args.val_fraction < 1:
        parser.error("val-fraction must be in (0,1)")
    for name in ("limit_episodes", "max_train_batches", "max_eval_batches"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    return args


@torch.inference_mode()
def evaluate_phases(model, loader, *, device, args, distributed=None):
    model.eval()
    rows = []
    for index, batch in enumerate(loader):
        if args.max_eval_batches is not None and index >= args.max_eval_batches:
            break
        with autocast_context(device, args.precision):
            predicted = model(
                batch["left"].to(device), batch["right"].to(device), vlm_features=batch["vlm_features"].to(device)
            )
        predicted = predicted.float().cpu().flatten() / args.delta_scale
        target = batch["target"].flatten() / args.delta_scale
        if not torch.isfinite(predicted).all():
            raise ValueError("Nonfinite validation prediction")
        rows.extend(
            {"pred_delta": float(p), "target_delta": float(t), "phase": int(phase), "eligible_for_metrics": True}
            for p, t, phase in zip(predicted, target, batch["phase"], strict=True)
        )
    if distributed is not None:
        rows = [row for part in distributed.gather(rows) for row in part]
    return summarize_phase_rows(rows, moving_epsilon=args.moving_epsilon, motion_threshold=args.motion_threshold)


def summarize_phase_rows(rows, *, moving_epsilon, motion_threshold):
    values = {"all": compute_metrics(rows, moving_epsilon=moving_epsilon, motion_threshold=motion_threshold)}
    for phase, name in ((0, "approaching"), (1, "contact")):
        values[name] = compute_metrics(
            [row for row in rows if row["phase"] == phase],
            moving_epsilon=moving_epsilon,
            motion_threshold=motion_threshold,
        )
    scores = [values[name]["mae"] for name in ("approaching", "contact") if values[name] is not None]
    values["balanced_phase_mae"] = sum(scores) / len(scores) if scores else None
    return values


def prepare_distributed_features(episodes, args, identity, width, context, extractor_factory):
    options = {
        "width": width,
        "batch_size": args.vlm_batch_size,
        "device": args.vlm_device or str(context.device),
        "tokenizer_path": args.tokenizer_path,
        "extractor_factory": extractor_factory,
    }
    directory = args.cache_dir / "vlm"
    if context.world_size > 1 or os.environ.get("LINGAO_WORKSPACE_HANDOVER_DIR"):
        ready = context.primary_call(lambda: vlm_cache_complete(episodes, directory, identity, width))
        if not ready and os.environ.get("LINGAO_WORKSPACE_HANDOVER_DIR"):
            raise ValueError("Workspace handover must reuse the complete existing VLM cache; extraction is disabled")
        if not ready:
            keys, _, _, _ = vlm_cache_spec(episodes, directory, identity, width)
            local_keys = keys[context.rank :: context.world_size]
            shard = (
                prepare_vlm_cache(episodes, directory / "shards", identity, chunk_keys=local_keys, **options)
                if local_keys
                else None
            )
            shards = context.gather(shard.metadata if shard is not None else None)
            context.primary_call(lambda: merge_vlm_caches(episodes, directory, identity, shards, width))
    return prepare_vlm_cache(episodes, directory, identity, **options)


def run_training(args, *, extractor_factory=None, identity_override=None, feature_width=None):
    mark_stage("distributed_initialization")
    context = None
    try:
        context = DistributedRun.start(args.device, prepare_only=args.prepare_only)
        return _run_training(args, context, extractor_factory, identity_override, feature_width)
    except Exception as error:
        logging.exception("Training failed at stage=%s rank=%s", _TRAINING_STATE["stage"], os.environ.get("RANK", "0"))
        try:
            save_failure(args, error)
        except Exception:
            logging.exception("Could not save the diagnostic error JSON; preserving the original exception")
        raise
    finally:
        if context is not None:
            if sys.exc_info()[0] is None:
                context.close()
            else:
                try:
                    context.close()
                except Exception:
                    logging.exception("Distributed cleanup also failed; preserving the original exception")


def _run_training(args, context, extractor_factory, identity_override, feature_width):
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    output = args.output_dir.resolve()

    def check_output():
        if output.exists() and any(output.iterdir()) and not args.resume:
            raise FileExistsError(f"Choose a new output directory: {output}")
        if args.resume and not (output / "last.pt").is_file():
            raise FileNotFoundError("Resume requires OUTPUT_DIR/last.pt")
        output.mkdir(parents=True, exist_ok=True)

    mark_stage("output_directory_check_and_rank0_broadcast")
    context.primary_call(check_output)
    if args.batch_size % (2 * context.world_size):
        raise ValueError("Global batch-size must be divisible by 2 * WORLD_SIZE")
    local_batch = args.batch_size // context.world_size
    if context.world_size > 1 and args.vlm_device is not None:
        raise ValueError("DDP assigns one local GPU per VLM extractor; omit --vlm-device")
    logging.info(
        "Rank %d/%d device=%s global_batch=%d per_rank_batch=%d",
        context.rank,
        context.world_size,
        context.device,
        args.batch_size,
        local_batch,
    )
    mark_stage("dataset_indexing")
    logging.info("Indexing native 90Hz LeRobot episodes and contact phases")
    episodes = discover_native_episodes(
        args.data_dir,
        near_seconds=args.near_contact_seconds,
        closing_epsilon=args.closing_epsilon,
        stable_frames=args.stable_contact_frames,
        limit=args.limit_episodes,
        data_dirs=args.data_dirs,
    )
    splits = split_episode_keys(episodes, val_fraction=args.val_fraction, seed=args.seed)
    base = {
        "sample_contract": SAMPLE_CONTRACT,
        "sample_rate_hz": 90,
        "chunk_size_30hz": 30,
        "network_inputs": ["vlm_features", "left_defm_change", "right_defm_change"],
        "label": "native_action_gripper[n+1]-native_action_gripper[n]",
        "splits": splits,
        "episodes": [ep.summary() for ep in episodes],
    }
    if args.data_dirs is not None:
        base["source_data_dirs"] = sorted({str(logical_path(ep.root)) for ep in episodes})
    if args.prepare_only:
        base["status"] = "prepared_only_no_vlm_or_model_inference"
        atomic_json(output / "preparation.json", base)
        logging.info("Preparation: %s", output / "preparation.json")
        return base
    # Spawned data workers and metadata-only inspection do not import the model tree.
    from openpi.models_pytorch.tactile_gripper_delta import CHECKPOINT_FORMAT_VERSION
    from openpi.models_pytorch.tactile_gripper_delta import TactileGripperDelta
    from openpi.models_pytorch.tactile_gripper_delta import TactileGripperDeltaConfig

    device = context.device
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("CPU verification uses --precision fp32")
    if device.type == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU does not support BF16")
    mark_stage("checkpoint_signature_and_rank0_broadcast")
    identity = context.primary_call(
        lambda: identity_override or checkpoint_signature(args.vtla_checkpoint, args.tokenizer_path)
    )
    if feature_width is None:
        from openpi.models.gemma import get_config

        saved = json.loads((args.vtla_checkpoint / "model_config.json").read_text())
        feature_width = get_config(saved["paligemma_variant"]).width
    store = ChunkPixelStore(args.cache_dir / "pixels", args.image_size)
    logging.info("Preparing compressed defm_change chunks and exact black/holding filter")
    mark_stage("tactile_cache_preparation")
    if context.world_size > 1:
        prepare_phase_pixels(
            episodes,
            store,
            workers=args.cache_workers,
            rank=context.rank,
            world_size=context.world_size,
            apply_filter=False,
        )
        context.barrier()
    mark_stage("contact_phase_black_filter")
    filter_summary = prepare_phase_pixels(episodes, store, workers=args.cache_workers)
    mark_stage("vlm_feature_preparation")
    features = prepare_distributed_features(episodes, args, identity, feature_width, context, extractor_factory)
    config = TactileGripperDeltaConfig(
        image_size=args.image_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        encoder_depth=args.encoder_depth,
        trunk_depth=args.trunk_depth,
        head_dims=tuple(args.head_dims),
        dropout=args.dropout,
        delta_scale=args.delta_scale,
        sample_rate_hz=90,
        vlm_embed_dim=feature_width,
        vlm_projection_dim=args.vlm_projection_dim,
    )
    excluded = {
        "output_dir",
        "cache_dir",
        "device",
        "vlm_device",
        "num_workers",
        "cache_workers",
        "cpu_threads",
        "vlm_batch_size",
        "resume",
        "prepare_only",
    }
    if args.data_dirs is None:
        excluded.add("data_dirs")
    from openpi.workspace_paths import logical_contract

    contract = logical_contract({k: v for k, v in vars(args).items() if k not in excluded})
    if context.world_size > 1:
        contract["world_size"] = context.world_size
    base.update(
        episodes=[ep.summary() for ep in episodes],
        filter=filter_summary,
        vlm_features=logical_contract(features.metadata),
        training_contract=contract,
        validation_note="Episode holdout; frozen VTLA may have seen these episodes during its own training",
    )
    signature = digest_json(base)
    resume = torch.load(output / "last.pt", map_location="cpu", weights_only=True) if args.resume else None
    if resume is not None and (
        resume.get("data_signature") != signature or resume.get("model_config") != dataclasses.asdict(config)
    ):
        raise ValueError("Resume requires identical data, phase rules, model, frozen VLM and training contract")

    handover_name = os.environ.get("LINGAO_WORKSPACE_HANDOVER_DIR")
    handover = physical_path(handover_name) if handover_name else None
    if handover is not None:
        if resume is None or len(resume.get("rank_rng_states", [])) != context.world_size:
            raise ValueError("Workspace handover requires a full checkpoint with the original per-rank RNG states")
        for key in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
            if key not in resume:
                raise ValueError(f"Checkpoint is missing {key}")

        def await_workspace_switch():
            atomic_json(
                handover / "validated.json",
                {
                    "epoch": resume["epoch"],
                    "global_step": resume["global_step"],
                    "data_signature": signature,
                    "world_size": context.world_size,
                    "model_config_validated": True,
                    "optimizer_checkpoint_present": True,
                },
            )
            logging.info("Resume contract verified; waiting for workspace path switch")
            deadline = time.monotonic() + 600
            while not (handover / "go").is_file():
                if (handover / "abort").exists() or time.monotonic() > deadline:
                    raise RuntimeError("Workspace handover was cancelled or timed out")
                time.sleep(0.25)

        context.primary_call(await_workspace_switch)
        # The old process can finish another checkpoint while validation runs.
        # Reload after it stops so no completed epoch is discarded during handover.
        resume = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if resume["data_signature"] != signature or resume["model_config"] != dataclasses.asdict(config):
            raise ValueError("Checkpoint contract changed during workspace handover")

    def write_configuration():
        if not args.resume:
            saved_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            saved_args["distributed_world_size"] = context.world_size
            atomic_json(output / "train_config.json", saved_args)
            atomic_json(output / "data_manifest.json", base)

    mark_stage("training_configuration_write")
    context.primary_call(write_configuration)
    datasets = {
        name: VLMGripperDataset(
            [ep for ep in episodes if ep.key in keys],
            store,
            features,
            delta_scale=args.delta_scale,
            moving_epsilon=args.moving_epsilon,
        )
        for name, keys in splits.items()
    }
    sampler = BalancedContactBatchSampler(
        datasets["train"],
        args.batch_size,
        seed=args.seed,
        max_batches=args.max_train_batches,
        chunks_per_phase=args.chunks_per_phase,
    )
    if context.world_size > 1:
        sampler = DistributedContactBatchSampler(
            sampler, datasets["train"].phase, rank=context.rank, world_size=context.world_size
        )
    options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    if args.num_workers:
        options.update(multiprocessing_context="spawn", persistent_workers=True)
    train_loader = DataLoader(datasets["train"], batch_sampler=sampler, **options)
    validation_data = datasets["val"]
    if context.world_size > 1:
        validation_data = Subset(validation_data, range(context.rank, len(validation_data), context.world_size))
    val_loader = DataLoader(validation_data, batch_size=local_batch, shuffle=False, **options)
    context.primary_call(
        lambda: atomic_json(output / "sample_summary.json", {k: value.summary() for k, value in datasets.items()})
    )
    mark_stage("corrector_model_and_ddp_initialization")
    torch.manual_seed(args.seed)
    model = TactileGripperDelta(config).to(device)
    raw_model = model
    if context.world_size > 1:
        model = DistributedDataParallel(
            raw_model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
        torch.manual_seed(args.seed + context.rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.precision == "fp16")
    start, step, best_score = 0, 0, math.inf
    if resume is not None:
        raw_model.load_state_dict(resume["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        scaler.load_state_dict(resume["scaler_state_dict"])
        states = resume.get("rank_rng_states")
        if context.world_size > 1 and (states is None or len(states) != context.world_size):
            raise ValueError("Resume requires the original world size and per-rank RNG states")
        rng = states[context.rank] if states is not None else resume
        torch.set_rng_state(rng["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda_rng_state"], device)
        start, step, best_score = resume["epoch"], resume["global_step"], resume["best_score"]
        del resume
    if handover is not None:
        context.primary_call(
            lambda: atomic_json(
                handover / "ready.json",
                {
                    "epoch": start,
                    "global_step": step,
                    "data_signature": signature,
                    "optimizer_state_loaded": True,
                    "scheduler_state_loaded": True,
                    "per_rank_rng_restored": True,
                },
            )
        )
    handover_step_reported = False
    log_context = (
        (output / "metrics.jsonl").open("a" if args.resume else "x") if context.primary else contextlib.nullcontext()
    )
    with log_context as log:
        for epoch in range(start, args.epochs):
            begun = time.monotonic()
            mark_stage(f"train_epoch_{epoch + 1}")
            model.train()
            sampler.set_epoch(epoch)
            loss_sum, seen, approaching = 0.0, 0, 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, args.precision):
                    predicted = model(
                        batch["left"].to(device),
                        batch["right"].to(device),
                        vlm_features=batch["vlm_features"].to(device),
                    )
                loss = F.smooth_l1_loss(predicted.float(), batch["target"].to(device), beta=args.loss_beta)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                backward_and_step(loss, model, optimizer, scaler, args.grad_clip)
                count = len(predicted)
                seen += count
                approaching += int((batch["phase"] == 0).sum())
                loss_sum += float(loss.detach()) * count
                step += 1
                if handover is not None and not handover_step_reported:
                    context.primary_call(
                        lambda epoch=epoch, step=step: atomic_json(
                            handover / "first_step.json",
                            {
                                "epoch": epoch + 1,
                                "global_step": step,
                                "world_size": context.world_size,
                                "data_signature": signature,
                            },
                        )
                    )
                    handover_step_reported = True
            loss_sum, seen, approaching = context.sum_totals(loss_sum, seen, approaching)
            if approaching * 2 != seen:
                raise RuntimeError("Contact sampler violated exact 50/50 balance")
            mark_stage(f"validation_epoch_{epoch + 1}")
            validation = evaluate_phases(raw_model, val_loader, device=device, args=args, distributed=context)
            score = validation["balanced_phase_mae"]
            if score is None or not math.isfinite(score):
                raise ValueError("No finite validation phase metric")
            scheduler.step()
            entry = {
                "epoch": epoch + 1,
                "global_step": step,
                "train_scaled_loss": loss_sum / seen,
                "train_samples": seen,
                "train_approaching": approaching,
                "train_contact": seen - approaching,
                "world_size": context.world_size,
                "global_batch_size": args.batch_size,
                "per_rank_batch_size": local_batch,
                "validation": validation,
                "elapsed_seconds": time.monotonic() - begun,
            }
            if context.primary:
                logging.info("%s", json.dumps(entry, allow_nan=False))
                log.write(json.dumps(entry, allow_nan=False) + "\n")
                log.flush()
            improved = score < best_score
            best_score = min(best_score, score)
            rng = {
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            rank_rng_states = context.gather(rng)

            def save_epoch(
                epoch=epoch,
                step=step,
                best_score=best_score,
                validation=validation,
                improved=improved,
                rank_rng_states=rank_rng_states,
            ):
                payload = {
                    "format_version": CHECKPOINT_FORMAT_VERSION,
                    "model_config": dataclasses.asdict(config),
                    "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    "epoch": epoch + 1,
                    "global_step": step,
                    "best_score": best_score,
                    "validation": validation,
                    "data_signature": signature,
                    "vlm_conditioning": features.metadata,
                    "expected_contact": [1, 1],
                    "sample_contract": SAMPLE_CONTRACT,
                    "world_size": context.world_size,
                }
                if improved:
                    atomic_save(payload, output / "best.pt")
                payload.update(
                    optimizer_state_dict=optimizer.state_dict(),
                    scheduler_state_dict=scheduler.state_dict(),
                    scaler_state_dict=scaler.state_dict(),
                    rank_rng_states=rank_rng_states,
                    **rank_rng_states[0],
                )
                atomic_save(payload, output / "last.pt")

            mark_stage(f"checkpoint_epoch_{epoch + 1}")
            context.primary_call(save_epoch)

    def finish():
        best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        result = {"best_epoch": best["epoch"], "validation": best["validation"], "output_dir": str(output)}
        atomic_json(output / "validation_metrics.json", result)
        return result

    return context.primary_call(finish)


@record
def main(argv=None):
    args = parse_args(argv)
    rank = int(os.environ.get("RANK", "0"))
    directory = diagnostic_directory(args)
    directory.mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    log_file = logging.FileHandler(directory / f"rank{rank}.log", encoding="utf-8")
    log_file.setLevel(logging.INFO)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[console, log_file], force=True
    )
    logging.info(
        "Training diagnostics: %s | PID=%d | CUDA_VISIBLE_DEVICES=%s",
        directory,
        os.getpid(),
        os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    )
    result = run_training(args)
    if rank == 0:
        print(
            json.dumps(result if "best_epoch" in result else {"preparation": str(args.output_dir)}, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()

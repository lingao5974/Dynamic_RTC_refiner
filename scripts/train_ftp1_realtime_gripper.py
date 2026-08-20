#!/usr/bin/env python3
"""Train the standalone 90 Hz Daimon gripper-position correction model.

Run the existing VTLA trainer first.  This script freezes that checkpoint and
optimizes only ``FTP1RealtimePlanner``.  Every sample reaches the realtime
model; ``planner_action_index`` masks the already-executed prefix on the fixed
90-step timeline instead of shifting a suffix to the front.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src", _REPO_ROOT / "packages" / "openpi-client" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from openpi.daimon_action_layout import get_daimon_ftp1_layout_indices
from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset
from openpi.models.model import Observation
from openpi.models_pytorch.ftp1_realtime_gripper_planner import FTP1RealtimePlannerConfig
from openpi.models_pytorch.ftp1_realtime_gripper_planner import RealtimePlannerContext
from openpi.models_pytorch.ftp1_realtime_gripper_planner import compute_vtla_compatibility_fingerprint
from openpi.models_pytorch.ftp1_realtime_gripper_planner import mask_nominal_actions
from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper
from openpi.policies.ftp1_realtime_gripper_inference_wrapper import encode_realtime_inputs


@dataclasses.dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _setup_distributed(requested_device: str) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    enabled = world_size > 1
    if enabled:
        if not torch.cuda.is_available():
            raise RuntimeError("Multi-GPU realtime Transformer training requires CUDA")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        if not dist.is_initialized():
            # Rank 0 streams the complete frozen VTLA checkpoint once for the
            # compatibility fingerprint. Allow slow shared storage without
            # making peers waiting in their first DDP collective time out.
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                timeout=datetime.timedelta(minutes=60),
                device_id=device,
            )
    else:
        device = torch.device(requested_device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
    return DistributedContext(enabled, rank, local_rank, world_size, device)


def _distributed_barrier(distributed: DistributedContext) -> None:
    if distributed.enabled:
        dist.barrier(device_ids=[distributed.local_rank])


def _per_rank_batch_size(global_batch_size: int, world_size: int) -> int:
    if global_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"Global batch_size={global_batch_size} must be divisible by world_size={world_size}"
        )
    return global_batch_size // world_size


def _all_reduce_sum(value: torch.Tensor, distributed: DistributedContext) -> torch.Tensor:
    if distributed.enabled:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def _global_restart_counts(local_counts: np.ndarray, distributed: DistributedContext) -> np.ndarray:
    counts = torch.as_tensor(local_counts, dtype=torch.long, device=distributed.device)
    _all_reduce_sum(counts, distributed)
    return counts.cpu().numpy()


def _require_all_finite(
    named_tensors: dict[str, torch.Tensor],
    distributed: DistributedContext,
) -> None:
    """Fail every rank together when this rank or another rank sees NaN/Inf."""
    local_nonfinite = [
        name
        for name, value in named_tensors.items()
        if not bool(torch.isfinite(value.detach()).all().item())
    ]
    all_ranks_finite = torch.tensor(
        0 if local_nonfinite else 1,
        dtype=torch.int32,
        device=distributed.device,
    )
    if distributed.enabled:
        dist.all_reduce(all_ranks_finite, op=dist.ReduceOp.MIN)
    if not bool(all_ranks_finite.item()):
        detail = ", ".join(local_nonfinite) if local_nonfinite else "a tensor on another DDP rank"
        raise FloatingPointError(f"Non-finite realtime Transformer training values detected: {detail}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train the standalone FTP1 realtime gripper-position refiner.")
    parser.add_argument("--vtla_checkpoint_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--data_dirs", nargs="*", default=None, help="Override data_dirs saved by VTLA.")
    parser.add_argument("--repo_id", default=None, help="Expected VTLA dataset/norm contract repo_id.")
    parser.add_argument("--domain_name", default="daimon")
    parser.add_argument("--device", default="cuda:0", help="Single-process device; torchrun uses LOCAL_RANK.")
    parser.add_argument("--num_inference_steps", type=int, default=5)
    parser.add_argument("--num_train_steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=1, help="Global batch size across all DDP ranks.")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upsample_factor", type=int, default=3)
    parser.add_argument(
        "--tactile_history_frames",
        type=int,
        default=3,
        help="Number of encoded tactile frames consumed by the realtime planner.",
    )
    parser.add_argument(
        "--input_tactile_history_frames",
        type=int,
        default=None,
        help="Expected raw VTLA tactile history. Must match train_config.json.",
    )
    parser.add_argument("--image_size", type=int, default=None, help="Expected VTLA image size.")
    parser.add_argument("--tactile_modality", default=None, help="Expected VTLA tactile modality.")
    parser.add_argument("--tactile_sensor_name", default=None, help="Expected VTLA tactile sensor name.")
    parser.add_argument("--current_subframe", type=int, default=None, help="Expected VTLA current subframe.")
    parser.add_argument("--max_episode_cache_size", type=int, default=None)
    parser.add_argument("--daimon_video_backend", choices=["episode_cache", "lerobot"], default=None)
    parser.add_argument("--lerobot_video_tolerance_s", type=float, default=None)
    parser.add_argument("--lerobot_video_backend", default=None)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mlp_dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--single_arm_action_rep_dim", type=int, default=48)
    parser.add_argument("--reserved_action_dim", type=int, default=None)
    parser.add_argument("--action_joint_rep", choices=["mix", "abs", "relative"], default=None)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    positive_integer_fields = (
        "num_inference_steps",
        "num_train_steps",
        "batch_size",
        "save_interval",
        "log_interval",
        "upsample_factor",
        "tactile_history_frames",
        "hidden_dim",
        "num_layers",
        "num_heads",
        "mlp_dim",
        "single_arm_action_rep_dim",
    )
    invalid_positive = [name for name in positive_integer_fields if getattr(args, name) <= 0]
    if invalid_positive:
        raise ValueError(f"Training arguments must be positive integers: {invalid_positive}")
    if args.num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    if args.input_tactile_history_frames is not None and args.input_tactile_history_frames <= 0:
        raise ValueError("input_tactile_history_frames must be positive")
    if args.image_size is not None and args.image_size <= 0:
        raise ValueError("image_size must be positive")
    if args.max_episode_cache_size is not None and args.max_episode_cache_size < 0:
        raise ValueError("max_episode_cache_size must be non-negative")
    if args.lerobot_video_tolerance_s is not None and args.lerobot_video_tolerance_s < 0:
        raise ValueError("lerobot_video_tolerance_s must be non-negative")
    if args.hidden_dim % args.num_heads != 0:
        raise ValueError("hidden_dim must be divisible by num_heads")
    if args.upsample_factor != 3:
        raise ValueError("upsample_factor must be 3 for Daimon's 30Hz-to-90Hz control contract")
    if args.tactile_history_frames < args.upsample_factor:
        raise ValueError("tactile_history_frames must be at least upsample_factor")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("dropout must be finite and in [0, 1)")


def _identity_collate(samples: list[dict]) -> list[dict]:
    return samples


def _load_train_config(checkpoint_dir: Path) -> dict:
    path = checkpoint_dir / "train_config.json"
    if not path.exists():
        raise FileNotFoundError(f"VTLA train_config.json not found: {path}")
    with path.open() as file:
        return json.load(file)


def _checkpoint_contract_value(
    saved: dict,
    name: str,
    requested,
    *,
    fallback,
    cast,
):
    """Resolve one saved VTLA input contract and reject launcher drift."""
    saved_value = cast(saved.get(name, fallback))
    if requested is None:
        return saved_value
    requested_value = cast(requested)
    if requested_value != saved_value:
        raise ValueError(
            f"VTLA input contract mismatch for {name}: "
            f"launcher requested {requested_value!r}, checkpoint saved {saved_value!r}"
        )
    return saved_value


def _make_data_config(args: argparse.Namespace, vtla_checkpoint_dir: Path) -> SimpleNamespace:
    saved = _load_train_config(vtla_checkpoint_dir)
    saved_dirs = saved.get("data_dirs") or []
    if not saved_dirs:
        fallback = saved.get("lerobot_data_dir") or saved.get("data_dir") or ""
        saved_dirs = [fallback] if fallback else []
    data_dirs = list(args.data_dirs) if args.data_dirs else list(saved_dirs)
    if not data_dirs:
        raise ValueError("No LeRobot data directories found; pass --data_dirs explicitly")

    repo_id = _checkpoint_contract_value(saved, "repo_id", args.repo_id, fallback="", cast=str)
    image_size = _checkpoint_contract_value(saved, "image_size", args.image_size, fallback=224, cast=int)
    input_tactile_history_frames = _checkpoint_contract_value(
        saved,
        "tactile_history_frames",
        args.input_tactile_history_frames,
        fallback=9,
        cast=int,
    )
    tactile_modality = _checkpoint_contract_value(
        saved, "tactile_modality", args.tactile_modality, fallback="defm", cast=str
    )
    tactile_sensor_name = _checkpoint_contract_value(
        saved, "tactile_sensor_name", args.tactile_sensor_name, fallback="daimon", cast=str
    )
    current_subframe = _checkpoint_contract_value(
        saved, "current_subframe", args.current_subframe, fallback=0, cast=int
    )
    single_arm_action_rep_dim = _checkpoint_contract_value(
        saved,
        "single_arm_action_rep_dim",
        args.single_arm_action_rep_dim,
        fallback=48,
        cast=int,
    )
    reserved_action_dim = _checkpoint_contract_value(
        saved, "reserved_action_dim", args.reserved_action_dim, fallback=15, cast=int
    )
    action_joint_rep = _checkpoint_contract_value(
        saved, "action_joint_rep", args.action_joint_rep, fallback="relative", cast=str
    )

    return SimpleNamespace(
        assets_dirs=vtla_checkpoint_dir.parent,
        repo_id=repo_id,
        data_dir=data_dirs[0],
        lerobot_data_dir=data_dirs[0],
        data_dirs=data_dirs,
        prompt=saved.get("prompt", ""),
        image_size=image_size,
        tactile_history_frames=input_tactile_history_frames,
        tactile_modality=tactile_modality,
        tactile_sensor_name=tactile_sensor_name,
        current_subframe=current_subframe,
        max_episode_cache_size=(
            int(args.max_episode_cache_size)
            if args.max_episode_cache_size is not None
            else int(saved.get("max_episode_cache_size", 2))
        ),
        daimon_video_backend=(
            str(args.daimon_video_backend)
            if args.daimon_video_backend is not None
            else str(saved.get("daimon_video_backend", "lerobot"))
        ),
        lerobot_video_tolerance_s=(
            float(args.lerobot_video_tolerance_s)
            if args.lerobot_video_tolerance_s is not None
            else float(saved.get("lerobot_video_tolerance_s", 0.02))
        ),
        lerobot_video_backend=(
            str(args.lerobot_video_backend)
            if args.lerobot_video_backend is not None
            else str(saved.get("lerobot_video_backend", ""))
        ),
        use_val_dataset=False,
        val_ratio=0.0,
        seed=int(saved.get("seed", args.seed)),
        single_arm_action_rep_dim=single_arm_action_rep_dim,
        reserved_action_dim=reserved_action_dim,
        action_joint_rep=action_joint_rep,
    )


def _stack_observations(observations: list[Observation]) -> Observation:
    def cat_dict(name: str) -> dict[str, torch.Tensor] | None:
        first = getattr(observations[0], name)
        if first is None:
            return None
        return {key: torch.cat([getattr(obs, name)[key] for obs in observations], dim=0) for key in first}

    tactile_sensors = None
    if observations[0].tactile_sensors is not None:
        tactile_sensors = {
            key: [sensor for obs in observations for sensor in obs.tactile_sensors[key]]
            for key in observations[0].tactile_sensors
        }
    return Observation(
        images=cat_dict("images"),
        image_masks=cat_dict("image_masks"),
        state=torch.cat([obs.state for obs in observations], dim=0),
        state_masks=None,
        tokenized_prompt=torch.cat([obs.tokenized_prompt for obs in observations], dim=0),
        tokenized_prompt_mask=torch.cat([obs.tokenized_prompt_mask for obs in observations], dim=0),
        token_ar_mask=None,
        token_loss_mask=None,
        tactiles=cat_dict("tactiles"),
        tactile_function_areas=cat_dict("tactile_function_areas"),
        tactile_sensors=tactile_sensors,
        image_function_areas=None,
        domain_names=[name for obs in observations for name in (obs.domain_names or [])],
        action_masks=torch.cat([obs.action_masks for obs in observations], dim=0),
    )


def _build_observation_batch(
    wrapper: FTP1InferenceWrapper,
    samples: list[dict],
    *,
    use_planner_inputs: bool = False,
) -> Observation:
    observations = []
    for sample in samples:
        state = sample["planner_state"] if use_planner_inputs else sample["state"]
        tactile = sample["planner_tactile"] if use_planner_inputs else sample["tactile"]
        observations.append(
            wrapper.build_observation(
                images=sample["image"],
                state=state,
                prompt=sample["prompt"],
                tactiles=tactile,
                tactile_function_areas=sample["tactile_function_area"],
                tactile_sensors=sample["tactile_sensor"],
                action_mask=sample["action_mask"][None],
            )
        )
    return _stack_observations(observations)


def _save_checkpoint(
    output_dir: Path,
    *,
    step: int,
    vtla_checkpoint_dir: Path,
    planner: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: FTP1RealtimePlannerConfig,
    restart_counts: np.ndarray,
) -> Path:
    step_dir = output_dir / str(step)
    if step_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing Transformer checkpoint: {step_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the temporary directory next to, rather than inside, output_dir. A
    # SIGKILL can leave it behind, but neither checkpoint resolution nor the
    # launcher's completed-checkpoint check will mistake it for a numeric step.
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.{step}.tmp-",
            dir=output_dir.parent,
        )
    )
    try:
        # Make every numeric step directly deployable: it contains the frozen
        # VTLA inference assets and the independently trained Transformer.
        # Do not copy the VTLA optimizer because this checkpoint's optimizer.pt
        # belongs to the Transformer training state.
        shutil.copytree(
            vtla_checkpoint_dir,
            temporary_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("optimizer.pt", "*.tmp", ".DS_Store"),
        )
        state_dict = {key: value.detach().cpu().contiguous() for key, value in planner.state_dict().items()}
        safetensors.torch.save_file(state_dict, temporary_dir / "planner.safetensors")
        torch.save(optimizer.state_dict(), temporary_dir / "optimizer.pt")
        with (temporary_dir / "planner_config.json").open("w") as file:
            json.dump(dataclasses.asdict(config), file, indent=2)
        with (temporary_dir / "training_state.json").open("w") as file:
            json.dump({"step": step, "restart_action_index_counts": restart_counts.tolist()}, file, indent=2)
        os.replace(temporary_dir, step_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
    return step_dir


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    distributed = _setup_distributed(args.device)
    logging.basicConfig(
        level=logging.INFO if distributed.is_main else logging.WARNING,
        format=f"%(asctime)s rank={distributed.rank} %(levelname)s %(message)s",
        force=True,
    )
    per_rank_batch_size = _per_rank_batch_size(args.batch_size, distributed.world_size)
    process_seed = args.seed + distributed.rank
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)

    output_dir = Path(args.output_dir)
    if distributed.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    _distributed_barrier(distributed)
    if distributed.is_main:
        logging.info("Startup stage 1/4: loading frozen VTLA checkpoint")
    wrapper = FTP1InferenceWrapper(
        checkpoint_dir=args.vtla_checkpoint_dir,
        domain_name=args.domain_name,
        device=str(distributed.device),
        num_inference_steps=args.num_inference_steps,
    )
    wrapper.model.requires_grad_(False)
    wrapper.model.eval()
    if distributed.is_main:
        logging.info("Startup stage 1/4 complete: frozen VTLA loaded")

    data_config = _make_data_config(args, wrapper.ckpt_dir)
    if distributed.is_main:
        logging.info(
            "VTLA input contract: repo_id=%s data_dirs=%s image_size=%d raw_tactile_history=%d "
            "planner_tactile_history=%d modality=%s sensor=%s current_subframe=%d "
            "video_backend=%s/%s action_layout=%d+%d action_joint_rep=%s",
            data_config.repo_id,
            data_config.data_dirs,
            data_config.image_size,
            data_config.tactile_history_frames,
            args.tactile_history_frames,
            data_config.tactile_modality,
            data_config.tactile_sensor_name,
            data_config.current_subframe,
            data_config.daimon_video_backend,
            data_config.lerobot_video_backend or "default",
            data_config.single_arm_action_rep_dim,
            data_config.reserved_action_dim,
            data_config.action_joint_rep,
        )
    if data_config.action_joint_rep != "relative":
        raise ValueError(
            "Realtime gripper-position training requires the current relative joint+gripper VTLA contract; "
            f"checkpoint action_joint_rep={data_config.action_joint_rep!r}"
        )
    if args.tactile_history_frames > data_config.tactile_history_frames:
        raise ValueError(
            "Transformer tactile_history_frames cannot exceed the VTLA input history saved in train_config.json: "
            f"{args.tactile_history_frames} > {data_config.tactile_history_frames}"
        )
    _, gripper_indices = get_daimon_ftp1_layout_indices(
        data_config.single_arm_action_rep_dim,
        arm_side="left",
    )
    wrapper.require_normalization(
        ("state", "actions"),
        feature_indices={"actions": gripper_indices[0]},
        purpose="Realtime gripper-position training",
    )
    # Episode discovery checks every video and data file. Do it once on rank 0
    # and broadcast the still-empty dataset metadata instead of making eight
    # ranks rescan the same shared filesystem concurrently.
    dataset = None
    if distributed.is_main:
        logging.info("Startup stage 2/4: scanning LeRobot episode metadata once on rank 0")
        dataset = DaimonLeRobotDataset(
            data_config,
            wrapper.get_action_horizon(),
            split="train",
            realtime_gripper_enabled=True,
            realtime_upsample_factor=args.upsample_factor,
        )
    if distributed.enabled:
        dataset_payload = [dataset]
        dist.broadcast_object_list(dataset_payload, src=0, device=distributed.device)
        dataset = dataset_payload[0]
    if not isinstance(dataset, DaimonLeRobotDataset):
        raise RuntimeError("Failed to distribute DaimonLeRobotDataset metadata from rank 0")
    dataset.set_skip_normalization(True)
    if distributed.is_main:
        logging.info(
            "Startup stage 2/4 complete: %d rows; world_size=%d global_batch=%d per_rank_batch=%d",
            len(dataset),
            distributed.world_size,
            args.batch_size,
            per_rank_batch_size,
        )
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=distributed.world_size,
            rank=distributed.rank,
            shuffle=True,
            seed=args.seed,
            drop_last=False,
        )
        if distributed.enabled
        else None
    )
    if sampler is not None:
        sampler.set_epoch(0)
    loader = DataLoader(
        dataset,
        batch_size=per_rank_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=_identity_collate,
        drop_last=False,
    )
    if distributed.is_main:
        logging.info("Startup stage 3/4: waiting for the first decoded batch")
    iterator = iter(loader)

    # Infer standalone Transformer input widths from one real frozen-VTLA batch.
    try:
        first_samples = next(iterator)
    except StopIteration as error:
        raise RuntimeError("Eligible Transformer dataset is empty") from error
    if distributed.is_main:
        logging.info("Startup stage 3/4 complete: first batch decoded")
    first_observation = _build_observation_batch(wrapper, first_samples)
    first_realtime_observation = _build_observation_batch(wrapper, first_samples, use_planner_inputs=True)
    with torch.no_grad():
        if distributed.is_main:
            logging.info("Startup stage 4/4: running the first frozen-VTLA forward pass")
        _, first_context = wrapper.model.sample_actions(
            device=wrapper.device,
            observation=first_observation,
            num_steps=wrapper.num_inference_steps,
            return_realtime_context=True,
        )
        _, first_tactile_tokens, _ = encode_realtime_inputs(wrapper.model, first_realtime_observation)
    if distributed.is_main:
        logging.info("Startup stage 4/4 complete: starting Transformer optimization")
    # Only rank 0 serializes planner_config. Hashing the full VTLA checkpoint
    # on every rank would multiply shared-storage I/O by world_size.
    vtla_fingerprint = (
        compute_vtla_compatibility_fingerprint(
            wrapper.ckpt_dir,
            tactile_input_config_file=wrapper.model_config.tactile_input_config_file,
        )
        if distributed.is_main
        else ""
    )
    planner_config = FTP1RealtimePlannerConfig(
        action_dim=wrapper.get_action_dim(),
        action_horizon=wrapper.get_action_horizon(),
        vlm_kv_dim=first_context.vlm_key.shape[1] * first_context.vlm_key.shape[3],
        tactile_token_dim=first_tactile_tokens.shape[-1],
        upsample_factor=args.upsample_factor,
        tactile_history_frames=args.tactile_history_frames,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        dropout=args.dropout,
        single_arm_action_rep_dim=data_config.single_arm_action_rep_dim,
        action_joint_rep=data_config.action_joint_rep,
        vtla_checkpoint=str(wrapper.ckpt_dir),
        vtla_num_inference_steps=wrapper.num_inference_steps,
        vtla_compatibility_fingerprint=vtla_fingerprint,
        vtla_domain_name=args.domain_name,
    )
    planner = planner_config.create().to(distributed.device)
    train_model: torch.nn.Module
    if distributed.enabled:
        train_model = DistributedDataParallel(
            planner,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
    else:
        train_model = planner
    optimizer = torch.optim.AdamW(
        train_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    train_model.train()
    restart_counts = np.zeros(planner_config.action_horizon, dtype=np.int64)

    pending_samples = first_samples
    data_epoch = 0

    def next_samples() -> list[dict]:
        nonlocal data_epoch, iterator, pending_samples
        if pending_samples is not None:
            samples = pending_samples
            pending_samples = None
            return samples
        try:
            return next(iterator)
        except StopIteration:
            data_epoch += 1
            if sampler is not None:
                sampler.set_epoch(data_epoch)
            iterator = iter(loader)
            return next(iterator)

    step = 0
    while step < args.num_train_steps:
        samples = next_samples()
        observation = _build_observation_batch(wrapper, samples)
        realtime_observation = _build_observation_batch(wrapper, samples, use_planner_inputs=True)
        with torch.no_grad():
            _, context = wrapper.model.sample_actions(
                device=wrapper.device,
                observation=observation,
                num_steps=wrapper.num_inference_steps,
                return_realtime_context=True,
            )
            current_state, tactile_tokens, tactile_pad_mask = encode_realtime_inputs(
                wrapper.model,
                realtime_observation,
            )

        _require_all_finite({"VTLA nominal actions": context.nominal_actions}, distributed)
        masked_nominal_actions = mask_nominal_actions(context.nominal_actions, observation.action_masks)
        context = RealtimePlannerContext(
            nominal_actions=masked_nominal_actions,
            vlm_key=context.vlm_key,
            vlm_value=context.vlm_value,
            vlm_pad_mask=context.vlm_pad_mask,
        )

        targets = np.stack(
            [wrapper.normalize_action(sample["planner_target_actions"]) for sample in samples]
        )
        target_actions = torch.from_numpy(targets).to(device=wrapper.device, dtype=torch.float32)
        target_mask = torch.from_numpy(
            np.stack([sample["planner_target_mask"] for sample in samples])
        ).to(device=wrapper.device, dtype=torch.bool)
        action_index = torch.as_tensor(
            np.asarray([sample["planner_action_index"] for sample in samples]),
            device=wrapper.device,
            dtype=torch.long,
        )
        nominal_valid_mask = torch.from_numpy(
            np.stack([sample["planner_nominal_valid_mask"] for sample in samples])
        ).to(device=wrapper.device, dtype=torch.bool)
        np.add.at(restart_counts, action_index.detach().cpu().numpy(), 1)
        gripper_index = gripper_indices[0]

        optimizer.zero_grad(set_to_none=True)
        output = train_model(
            vlm_key=context.vlm_key,
            vlm_value=context.vlm_value,
            vlm_pad_mask=context.vlm_pad_mask,
            current_state=current_state,
            nominal_actions=context.nominal_actions,
            tactile_tokens=tactile_tokens,
            tactile_pad_mask=tactile_pad_mask,
            action_index=action_index,
            nominal_valid_mask=nominal_valid_mask,
        )
        nominal_gripper = planner.upsample_nominal_field(
            context.nominal_actions,
            output,
            field_index=gripper_index,
        )
        target_relative_position = target_actions[:, :, gripper_index : gripper_index + 1] - nominal_gripper
        target_gripper_mask = target_mask[:, :, gripper_index : gripper_index + 1]
        loss = planner.masked_loss(output, target_relative_position, target_gripper_mask)
        _require_all_finite(
            {
                "planner output": output.relative_position,
                "relative-position target": target_relative_position,
                "loss": loss,
            },
            distributed,
        )
        local_loss_weight = (
            output.valid_mask.unsqueeze(-1) & target_gripper_mask.to(dtype=torch.bool)
        ).sum().to(dtype=loss.dtype)
        global_loss_weight = _all_reduce_sum(local_loss_weight.detach().clone(), distributed)
        if float(global_loss_weight.item()) <= 0:
            raise RuntimeError("Realtime gripper batch contains no valid position targets")
        scaled_loss = loss * (distributed.world_size * local_loss_weight / global_loss_weight)
        scaled_loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(planner.parameters(), max_norm=1.0)
        _require_all_finite({"gradient norm": gradient_norm}, distributed)
        optimizer.step()
        step += 1

        global_loss_sum = _all_reduce_sum(loss.detach() * local_loss_weight, distributed)
        global_loss = global_loss_sum / global_loss_weight
        should_log = step == 1 or step % args.log_interval == 0
        should_save = step % args.save_interval == 0 or step == args.num_train_steps
        global_counts = (
            _global_restart_counts(restart_counts, distributed)
            if should_log or should_save
            else None
        )
        if should_log and distributed.is_main:
            logging.info(
                "step=%d gripper_position_loss=%.6f restart_coverage=%d/%d",
                step,
                float(global_loss.cpu()),
                int(np.count_nonzero(global_counts)),
                len(global_counts),
            )
        if should_save and distributed.is_main:
            saved = _save_checkpoint(
                output_dir,
                step=step,
                vtla_checkpoint_dir=wrapper.ckpt_dir,
                planner=planner,
                optimizer=optimizer,
                config=planner_config,
                restart_counts=global_counts,
            )
            logging.info("Saved combined VTLA + realtime gripper checkpoint: %s", saved)

    _distributed_barrier(distributed)
    if distributed.enabled:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

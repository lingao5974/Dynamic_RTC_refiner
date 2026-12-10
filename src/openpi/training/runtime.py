import dataclasses
import datetime
import logging
import os

import numpy as np
import torch
import torch.distributed as dist

from openpi.shared.wandb_compat import BACKEND_NAME
from openpi.shared.wandb_compat import wandb
import openpi.training.config as _config


def init_logging():
    # Set numpy print options to use decimal notation instead of scientific notation
    # This applies globally to all scripts that import this function
    import numpy as np

    np.set_printoptions(suppress=True, precision=12, floatmode="fixed")

    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming and BACKEND_NAME == "wandb" and (ckpt_dir / "wandb_id.txt").exists():
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        if BACKEND_NAME == "wandb":
            (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def _get_distributed_timeout_seconds() -> int:
    """Return the timeout used by every process-group collective."""
    raw_value = os.environ.get("TORCH_DISTRIBUTED_TIMEOUT_SECONDS", "1800")
    try:
        timeout_seconds = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"TORCH_DISTRIBUTED_TIMEOUT_SECONDS must be a positive integer, got {raw_value!r}.") from exc
    if timeout_seconds <= 0:
        raise ValueError(f"TORCH_DISTRIBUTED_TIMEOUT_SECONDS must be a positive integer, got {raw_value!r}.")
    return timeout_seconds


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        timeout_seconds = _get_distributed_timeout_seconds()

        # This setting is consumed while the process group is initialized.
        os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "INFO")
        torch.distributed.init_process_group(
            backend=backend,
            init_method="env://",
            timeout=datetime.timedelta(seconds=timeout_seconds),
        )

    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, process_rank: int):
    """Seed one distributed process; global rank avoids cross-node duplicates."""
    torch.manual_seed(seed + process_rank)
    np.random.seed(seed + process_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + process_rank)


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )

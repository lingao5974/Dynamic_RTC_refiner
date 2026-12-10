"""Single-node DDP coordination for the native tactile corrector."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


@dataclass
class DistributedRun:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device | None = None
    owns_group: bool = False

    @classmethod
    def start(cls, requested="auto", *, prepare_only=False):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if prepare_only and world_size > 1:
            raise ValueError("Run --prepare-only directly with Python, without torchrun")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid distributed rank/world size")
        if prepare_only:
            return cls(device=torch.device("cpu"))
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(requested)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable; check the NVIDIA driver and visible GPUs")
            device = torch.device("cuda", local_rank if world_size > 1 else device.index or 0)
            if device.index >= torch.cuda.device_count():
                raise ValueError("Not enough visible GPUs for LOCAL_RANK")
            torch.cuda.set_device(device)
        elif device.type != "cpu":
            raise ValueError("Training supports CPU or CUDA")
        context = cls(rank, world_size, local_rank, device)
        if world_size > 1:
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2))
                context.owns_group = True
            if dist.get_rank() != rank or dist.get_world_size() != world_size:
                raise ValueError("Process group does not match torchrun environment")
        return context

    @property
    def primary(self):
        return self.rank == 0

    def close(self):
        if self.owns_group:
            dist.destroy_process_group()

    def barrier(self):
        if self.world_size > 1:
            dist.barrier()

    def primary_call(self, function):
        """Propagate rank-zero I/O/hash failures rather than stranding peers."""
        if self.world_size == 1:
            return function()
        result = [None]
        if self.primary:
            try:
                result[0] = (True, function())
            except Exception as error:
                result[0] = (False, f"{type(error).__name__}: {error}")
        dist.broadcast_object_list(result, src=0)
        success, value = result[0]
        if not success:
            raise RuntimeError(f"Rank 0 failed: {value}")
        return value

    def gather(self, value):
        if self.world_size == 1:
            return [value]
        result = [None] * self.world_size
        dist.all_gather_object(result, value)
        return result

    def sum_totals(self, loss_sum, seen, approaching):
        values = torch.tensor([loss_sum, seen, approaching], dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        loss_sum, seen, approaching = values.cpu().tolist()
        return loss_sum, int(seen), int(approaching)


class DistributedContactBatchSampler(Sampler):
    """Partition global draws by phase; local batches retain exact 50/50 balance."""

    def __init__(self, sampler, phases, *, rank, world_size):
        if sampler.batch_size % (2 * world_size) or not 0 <= rank < world_size:
            raise ValueError("Global batch_size must be divisible by 2 * world_size")
        self.sampler, self.phases = sampler, phases
        self.rank, self.world_size = rank, world_size

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        for indices in self.sampler:
            local = []
            for phase in (0, 1):
                matching = [index for index in indices if self.phases[index] == phase]
                local.extend(matching[self.rank :: self.world_size])
            yield local

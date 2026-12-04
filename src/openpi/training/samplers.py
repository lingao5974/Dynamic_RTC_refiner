from __future__ import annotations

import math

import numpy as np
import torch


class EpisodeBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Yield fixed-size, episode-local batches with DDP-balanced counts."""

    def __init__(
        self,
        dataset,
        batch_size: int,
        *,
        shuffle: bool,
        seed: int,
        world_size: int = 1,
        rank: int = 0,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        self._batch_size = int(batch_size)
        self._shuffle = bool(shuffle)
        self._seed = int(seed)
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._epoch = 0
        self._start_batch = 0
        self._episode_starts = np.asarray(dataset.episode_starts, dtype=np.int64)
        self._episode_lengths = [int(info.length_30hz) for info in dataset.episode_infos]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_start_batch(self, start_batch: int) -> None:
        """Skip batch indices without loading and transforming their samples."""
        if not 0 <= start_batch <= len(self):
            raise ValueError(f"start_batch must be in [0, {len(self)}], got {start_batch}")
        self._start_batch = int(start_batch)

    def _build_batches(self) -> list[list[int]]:
        episode_order = list(range(len(self._episode_lengths)))
        rng = np.random.default_rng(self._seed + self._epoch)
        if self._shuffle:
            rng.shuffle(episode_order)

        batches: list[list[int]] = []
        for episode_idx in episode_order:
            start = int(self._episode_starts[episode_idx])
            length = int(self._episode_lengths[episode_idx])
            if length <= 0:
                continue
            # Randomize chunk origins inside the episode as well as batch order.
            # Adjacent origins produce almost identical, overlapping action chunks.
            # Keeping one episode per batch still amortizes full-video decoding.
            frames = np.arange(start, start + length)
            if self._shuffle:
                rng.shuffle(frames)
            for offset in range(0, length, self._batch_size):
                batch = frames[offset : offset + self._batch_size].tolist()
                source = batch[:]
                while len(batch) < self._batch_size:
                    batch.append(source[(len(batch) - len(source)) % len(source)])
                batches.append(batch)

        if self._shuffle:
            rng.shuffle(batches)
        if not batches:
            return []

        remainder = len(batches) % self._world_size
        if remainder:
            original = batches[:]
            batches.extend(
                original[index % len(original)][:]
                for index in range(self._world_size - remainder)
            )
        return batches[self._rank :: self._world_size]

    def __iter__(self):
        batches = self._build_batches()
        start_batch = self._start_batch
        # The offset belongs only to the first iterator after resume. The loader
        # may roll into the next epoch inside the same infinite iteration.
        self._start_batch = 0
        yield from batches[start_batch:]

    def __len__(self) -> int:
        total_batches = sum(math.ceil(length / self._batch_size) for length in self._episode_lengths if length > 0)
        return math.ceil(total_batches / self._world_size) if total_batches else 0

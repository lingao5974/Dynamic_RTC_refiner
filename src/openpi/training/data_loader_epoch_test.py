from itertools import islice
from typing import ClassVar

import torch

from openpi.training.data_loader import TorchDataLoader
from openpi.training.samplers import EpisodeBatchSampler


class _EpochAwareSampler(torch.utils.data.Sampler[int]):
    def __init__(self, dataset_size: int) -> None:
        self.dataset_size = dataset_size
        self.epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)

    def __iter__(self):
        return iter(range(self.dataset_size))

    def __len__(self) -> int:
        return self.dataset_size


def test_torch_data_loader_propagates_epoch_to_sampler_and_on_rollover() -> None:
    sampler = _EpochAwareSampler(dataset_size=4)
    loader = TorchDataLoader(
        list(range(4)),
        local_batch_size=2,
        sampler=sampler,
        num_workers=0,
        framework="pytorch",
    )

    loader.set_epoch(3)
    assert sampler.epochs[-1] == 3

    # Two batches exhaust epoch 3; requesting a third starts epoch 4.
    list(islice(iter(loader), 3))
    assert sampler.epochs[-1] == 4


class _EpisodeDataset(list):
    episode_starts: ClassVar[list[int]] = [0]
    episode_infos: ClassVar[list[object]] = [type("EpisodeInfo", (), {"length_30hz": 6})()]


def test_torch_data_loader_applies_resume_offset_before_loading_samples() -> None:
    dataset = _EpisodeDataset(range(6))
    batch_sampler = EpisodeBatchSampler(dataset, batch_size=2, shuffle=False, seed=0)
    loader = TorchDataLoader(
        dataset,
        local_batch_size=2,
        batch_sampler=batch_sampler,
        num_workers=0,
        framework="pytorch",
    )

    assert loader.set_epoch(0, start_batch=2)
    first_resumed_batch = next(iter(loader))
    assert first_resumed_batch.tolist() == [4, 5]


def test_torch_data_loader_applies_resume_offset_to_default_batch_sampler() -> None:
    loader = TorchDataLoader(
        list(range(8)),
        local_batch_size=2,
        shuffle=False,
        num_workers=0,
        framework="pytorch",
    )

    assert loader.set_epoch(0, start_batch=3)
    assert next(iter(loader)).tolist() == [6, 7]

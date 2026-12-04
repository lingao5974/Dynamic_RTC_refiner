from types import SimpleNamespace

import numpy as np

from openpi.training.samplers import EpisodeBatchSampler


def _dataset(lengths: list[int]):
    starts = []
    total = 0
    infos = []
    for length in lengths:
        starts.append(total)
        infos.append(SimpleNamespace(length_30hz=length))
        total += length
    return SimpleNamespace(episode_starts=starts, episode_infos=infos)


def test_episode_sampler_keeps_remainders_inside_episode() -> None:
    sampler = EpisodeBatchSampler(_dataset([3, 5]), batch_size=4, shuffle=False, seed=0)
    batches = list(sampler)
    assert len(batches) == 3
    assert batches[0] == [0, 1, 2, 0]
    assert batches[1] == [3, 4, 5, 6]
    assert batches[2] == [7, 7, 7, 7]


def test_episode_sampler_gives_equal_nonzero_batch_counts_to_ddp_ranks() -> None:
    dataset = _dataset([2])
    rank0 = EpisodeBatchSampler(dataset, batch_size=4, shuffle=False, seed=0, world_size=2, rank=0)
    rank1 = EpisodeBatchSampler(dataset, batch_size=4, shuffle=False, seed=0, world_size=2, rank=1)
    assert len(rank0) == len(rank1) == 1
    assert list(rank0) == [[0, 1, 0, 1]]
    assert list(rank1) == [[0, 1, 0, 1]]


def test_episode_sampler_resume_offset_is_one_shot() -> None:
    sampler = EpisodeBatchSampler(_dataset([3, 5]), batch_size=4, shuffle=False, seed=0)
    sampler.set_start_batch(1)

    assert list(sampler) == [[3, 4, 5, 6], [7, 7, 7, 7]]
    assert list(sampler) == [[0, 1, 2, 0], [3, 4, 5, 6], [7, 7, 7, 7]]


def test_shuffled_episode_batches_cover_frames_and_reduce_adjacent_chunk_repetition() -> None:
    dataset = _dataset([240, 240])
    samplers = [EpisodeBatchSampler(dataset, 24, shuffle=True, seed=42, world_size=2, rank=r) for r in range(2)]
    batches = [batch for sampler in samplers for batch in sampler]
    assert sorted(index for batch in batches for index in batch) == list(range(480))
    for batch in batches:
        assert len({index // 240 for index in batch}) == 1
        assert np.ptp(batch) > 24  # Origins span the episode rather than one adjacent 24-frame window.
    assert list(samplers[0]) == list(samplers[0])
    original = list(samplers[0])
    samplers[0].set_epoch(1)
    assert list(samplers[0]) != original

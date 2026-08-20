from types import SimpleNamespace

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

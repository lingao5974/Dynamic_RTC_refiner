from collections.abc import Iterator, Sequence
import itertools
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import numpy as np
import torch

import openpi.models.model as _model
from openpi.shared import array_typing as at
import openpi.training.config as _config
from openpi.training.samplers import EpisodeBatchSampler
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


def _unwrap_dataset(dataset: Dataset[T_co]) -> Dataset[T_co]:
    """Return the innermost dataset by stripping transformation wrappers."""
    visited_ids: set[int] = set()
    while True:
        inner = getattr(dataset, "_dataset", None)
        if inner is None or inner is dataset or id(inner) in visited_ids:
            break
        visited_ids.add(id(dataset))
        dataset = inner
    return dataset


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    sample_ratio: float = 1.0,
) -> tuple[Dataset, Dataset | None]:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")

    val_dataset = None
    if (hasattr(data_config, "lerobot_data_dir") and data_config.lerobot_data_dir) or getattr(
        data_config, "data_dirs", []
    ):
        from openpi.dataset_lerobot_daimon import DaimonLeRobotDataset

        dataset_cls = DaimonLeRobotDataset
        if getattr(data_config, "tactile_rtc", False):
            from openpi.dataset_daimon_tactile_rtc import DaimonTactileRTCDataset

            dataset_cls = DaimonTactileRTCDataset
        train_dataset = dataset_cls(data_config, action_horizon, split="train")
        if sample_ratio < 1.0:
            print(f"Training Dataset sample ratio: {sample_ratio}")
            train_dataset.set_sample_ratio(sample_ratio)
        if data_config.use_val_dataset:
            val_dataset = train_dataset.get_val_dataset()
            if val_dataset is not None and sample_ratio < 1.0:
                print(f"Validation dataset sample ratio: {sample_ratio}")
                val_dataset.set_sample_ratio(sample_ratio)
        return train_dataset, val_dataset

    raise ValueError("Set a direct Daimon data_dir or data_dirs")


def transform_dataset(
    dataset: Dataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    only_model_transforms: bool = False,
) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    """
    For only_model_transforms is True,
        the data transforms & normalization will be skipped by the PI-transform-chain, but be conducted inside the original dataset.
    """
    if only_model_transforms:
        return TransformedDataset(
            dataset,
            [
                *data_config.model_transforms.inputs,
            ],
        )

    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=(data_config.norm_type == "quantile")),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=(data_config.norm_type == "quantile")),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> tuple[
    DataLoader[tuple[_model.Observation, _model.Actions]], DataLoader[tuple[_model.Observation, _model.Actions]] | None
]:  # return (train_data_loader, val_data_loader)
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )  # return train_data_loader, val_data_loader


def _create_torch_data_loader(
    train_dataset: Dataset,
    data_config: _config.DataConfig,
    batch_size: int,
    shuffle: bool,
    num_batches: int | None,
    num_workers: int,
    seed: int,
    framework: str,
    domain_batch_split: bool,
    sharding: jax.sharding.Sharding | None = None,
):
    # Use TorchDataLoader for both frameworks
    sampler = None
    batch_sampler = None
    world_size = 1
    rank = 0
    effective_domain_batch_split = domain_batch_split
    base_dataset = _unwrap_dataset(train_dataset)

    effective_domain_batch_split = False
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            if not effective_domain_batch_split:
                sampler = torch.utils.data.distributed.DistributedSampler(
                    train_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=shuffle,
                    seed=seed,
                    drop_last=True,
                )
    else:
        world_size = jax.process_count()
        rank = jax.process_index()

    if batch_size % world_size != 0:
        raise ValueError(
            f"Global batch size {batch_size} must be divisible by world size {world_size}; "
            "otherwise ranks would silently train with a smaller effective batch."
        )
    local_batch_size = batch_size // world_size

    if local_batch_size <= 0:
        raise ValueError("Local batch size must be positive; increase batch_size or reduce world_size.")

    if (
        bool(getattr(data_config, "use_episode_batch_sampler", False))
        and hasattr(base_dataset, "episode_starts")
        and hasattr(base_dataset, "episode_infos")
    ):
        batch_sampler = EpisodeBatchSampler(
            dataset=base_dataset,
            batch_size=local_batch_size,
            shuffle=shuffle,
            seed=seed,
            world_size=world_size,
            rank=rank,
        )
        sampler = None
        logging.info(
            "Using EpisodeBatchSampler for %s: local_batch_size=%d, world_size=%d, rank=%d",
            type(base_dataset).__name__,
            local_batch_size,
            world_size,
            rank,
        )

    # Samplers use the same base seed on every rank so that they agree on one
    # global ordering before partitioning it. The DataLoader generator instead
    # uses a rank-specific seed because it drives worker RNG state and dataset
    # transforms; reusing it on rank 0 of every node would duplicate stochastic
    # action-index choices across nodes.
    loader_seed = seed + rank
    if batch_sampler is None and shuffle and hasattr(base_dataset, "episode_infos"):
        logging.info(
            "Cross-episode frame shuffle for %s: %d episodes; local_batch_size=%d, world_size=%d, rank=%d",
            type(base_dataset).__name__,
            len(base_dataset.episode_infos),
            local_batch_size,
            world_size,
            rank,
        )
    logging.info("local_batch_size=%d, data_loader_seed=%d (rank=%d)", local_batch_size, loader_seed, rank)
    train_data_loader = TorchDataLoader(
        train_dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),
        sampler=sampler,
        batch_sampler=batch_sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=loader_seed,
        framework=framework,
    )

    train_data_loader = DataLoaderImpl(data_config, train_data_loader)
    return train_data_loader


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    val_num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    load_zarr_norm_stats: bool = False,
    domain_batch_split: bool = False,
) -> tuple[
    DataLoader[tuple[_model.Observation, _model.Actions]], DataLoader[tuple[_model.Observation, _model.Actions]] | None
]:  # return (train_data_loader, val_data_loader)
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    train_dataset, val_dataset = create_torch_dataset(data_config, action_horizon, model_config)
    if load_zarr_norm_stats:
        train_dataset.load_norm_stats(
            independent_norm_mode=data_config.independent_norm_mode,
            norm_time_dim=data_config.norm_time_dim,
            norm_type=data_config.norm_type,
        )
        if val_dataset is not None:
            val_dataset.load_norm_stats(
                independent_norm_mode=data_config.independent_norm_mode,
                norm_time_dim=data_config.norm_time_dim,
                norm_type=data_config.norm_type,
            )

    only_model_transforms = (
        (hasattr(data_config, "dataset_config_path") and data_config.dataset_config_path)
        or (hasattr(data_config, "lerobot_data_dir") and data_config.lerobot_data_dir)
        or (hasattr(data_config, "data_dir") and data_config.data_dir)
        or (hasattr(data_config, "data_dirs") and data_config.data_dirs)
    )

    train_dataset = transform_dataset(
        train_dataset, data_config, skip_norm_stats=skip_norm_stats, only_model_transforms=only_model_transforms
    )
    train_data_loader = _create_torch_data_loader(
        train_dataset,
        data_config,
        batch_size,
        shuffle,
        num_batches,
        num_workers,
        seed,
        framework,
        domain_batch_split=domain_batch_split,
        sharding=sharding,
    )
    if val_dataset is not None:
        val_dataset = transform_dataset(
            val_dataset, data_config, skip_norm_stats=skip_norm_stats, only_model_transforms=only_model_transforms
        )
        # Check if validation dataset is empty before creating data loader
        val_dataset_len = len(val_dataset)
        if val_dataset_len == 0:
            logging.warning("Validation dataset is empty, skipping validation data loader creation.")
            val_data_loader = None
        else:
            val_data_loader = _create_torch_data_loader(
                val_dataset,
                data_config,
                batch_size,
                shuffle=False,
                num_batches=num_batches,
                num_workers=val_num_workers,
                seed=seed,
                framework=framework,
                domain_batch_split=domain_batch_split,
                sharding=sharding,
            )
    else:
        val_data_loader = None
    return train_data_loader, val_data_loader


class _ResumeBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Wrap any batch sampler with an inexpensive one-shot resume offset."""

    def __init__(self, batch_sampler: torch.utils.data.Sampler[list[int]]) -> None:
        self._batch_sampler = batch_sampler
        self._start_batch = 0

    def __len__(self) -> int:
        return len(self._batch_sampler)  # type: ignore[arg-type]

    def set_epoch(self, epoch: int) -> None:
        samplers = (self._batch_sampler, getattr(self._batch_sampler, "sampler", None))
        seen_ids: set[int] = set()
        for sampler in samplers:
            if sampler is None or id(sampler) in seen_ids:
                continue
            seen_ids.add(id(sampler))
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def set_start_batch(self, start_batch: int) -> None:
        if not 0 <= start_batch <= len(self):
            raise ValueError(f"start_batch must be in [0, {len(self)}], got {start_batch}")
        self._start_batch = int(start_batch)

    def __iter__(self):
        start_batch = self._start_batch
        self._start_batch = 0
        yield from itertools.islice(iter(self._batch_sampler), start_batch, None)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        batch_sampler: torch.utils.data.Sampler[list[int]] | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        loader_kwargs = {
            "dataset": typing.cast(torch.utils.data.Dataset, dataset),
            "num_workers": num_workers,
            "multiprocessing_context": mp_context,
            "persistent_workers": num_workers > 0,
            "pin_memory": torch.cuda.is_available(),  # Speed up CPU->GPU transfer
            # prefetch_factor defaults to 2 when num_workers > 0, None when num_workers = 0, will be set by default.
            "collate_fn": _collate_fn,
            "worker_init_fn": _worker_init_fn,
            "generator": generator,
        }
        if framework == "pytorch" and num_workers > 0:
            timeout_seconds = int(os.environ.get("FTP1_DATALOADER_TIMEOUT_SECONDS", "600"))
            if timeout_seconds < 0:
                raise ValueError("FTP1_DATALOADER_TIMEOUT_SECONDS must be non-negative")
            loader_kwargs["timeout"] = timeout_seconds
        if batch_sampler is None:
            if sampler is None:
                sampler = (
                    torch.utils.data.RandomSampler(dataset, generator=generator)
                    if shuffle
                    else torch.utils.data.SequentialSampler(dataset)
                )
            batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size=local_batch_size, drop_last=True)

        # Supplying a batch sampler is mutually exclusive with batch_size,
        # shuffle, sampler, and drop_last. Wrapping here makes resume skipping
        # cheap for the default RandomSampler and DistributedSampler too.
        resumable_batch_sampler = _ResumeBatchSampler(batch_sampler)
        loader_kwargs["batch_sampler"] = resumable_batch_sampler

        self._data_loader = torch.utils.data.DataLoader(**loader_kwargs)
        self._batch_sampler = resumable_batch_sampler
        self._epoch = 0

    def _set_sampler_start_batch(self, start_batch: int) -> bool:
        """Apply a one-shot batch offset when the active sampler supports it."""
        if start_batch == 0:
            return True
        samplers = (self._batch_sampler, self._data_loader.batch_sampler)
        seen_ids: set[int] = set()
        for sampler in samplers:
            if sampler is None or id(sampler) in seen_ids:
                continue
            seen_ids.add(id(sampler))
            if hasattr(sampler, "set_start_batch"):
                sampler.set_start_batch(start_batch)
                return True
        return False

    def _set_sampler_epoch(self, epoch: int) -> None:
        """Propagate an epoch to custom batch samplers and DistributedSampler."""
        samplers = (self._batch_sampler, self._data_loader.sampler)
        seen_ids: set[int] = set()
        for sampler in samplers:
            if sampler is None or id(sampler) in seen_ids:
                continue
            seen_ids.add(id(sampler))
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def set_epoch(self, epoch: int, *, start_batch: int = 0) -> bool:
        """Set sampler epoch and, when supported, a one-shot resume offset.

        Returns whether the offset can be applied at sampler level. Callers may
        fall back to consuming batches for samplers without offset support.
        """
        self._epoch = int(epoch)
        self._set_sampler_epoch(self._epoch)
        return self._set_sampler_start_batch(start_batch)

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            # Set epoch before creating new iterator to ensure all workers use the same epoch
            self._set_sampler_epoch(self._epoch)

            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, convert to torch tensors (skip strings)
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    # Convert to torch tensors, but keep strings as lists/arrays
                    def _to_tensor_or_keep(x):
                        # Keep strings and other non-numeric types as-is
                        if isinstance(x, (str, bytes)):
                            return x
                        # Check if it's a numpy array with string dtype
                        if isinstance(x, np.ndarray) and (x.dtype.kind == "U" or x.dtype.kind == "S"):
                            return x  # Keep string arrays as numpy arrays
                        # Try to convert to tensor
                        try:
                            return torch.as_tensor(x)
                        except (ValueError, TypeError):
                            # If conversion fails, return as-is (e.g., for lists of strings)
                            return x

                    yield jax.tree.map(_to_tensor_or_keep, batch)

            # Increment epoch for next iteration
            self._epoch += 1


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""

    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    # Handle string types separately - they should remain as lists, not be stacked
    def _stack_or_list(*xs):
        # Check if all elements are strings or if we can't convert to array
        try:
            # Try to convert to numpy array and stack
            arrays = [np.asarray(x) for x in xs]
            # Check if any is string type
            if any(arr.dtype.kind == "U" or arr.dtype.kind == "S" for arr in arrays if hasattr(arr, "dtype")):
                # Return as list for string types
                return list(xs)
            return np.stack(arrays, axis=0)
        except (ValueError, TypeError):
            # If stacking fails (e.g., for strings), return as list
            return list(xs)

    return jax.tree.map(_stack_or_list, *items)


def _worker_init_fn(worker_id: int) -> None:
    """Disable worker GPU preallocation and OpenCV's per-worker thread pools."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    # Workers are spawned, so OpenCV's parent-process setting is not inherited.
    # Parallelize at the worker level rather than creating a resize pool per worker.
    import cv2

    cv2.setNumThreads(1)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __len__(self) -> int:
        """Return the number of batches for this data loader."""
        # For TorchDataLoader, try to get length from batch_sampler or torch_loader
        if isinstance(self._data_loader, TorchDataLoader):
            if hasattr(self._data_loader, "_batch_sampler") and self._data_loader._batch_sampler is not None:
                # Use batch_sampler length (for domain_batch_split)
                return len(self._data_loader._batch_sampler)
            elif hasattr(self._data_loader, "torch_loader"):
                # Use torch DataLoader length
                return len(self._data_loader.torch_loader)
            else:
                raise NotImplementedError(
                    "Cannot determine length of TorchDataLoader without batch_sampler or torch_loader"
                )

        else:
            raise NotImplementedError(f"Cannot determine length for data loader type: {type(self._data_loader)}")

    def __iter__(self):
        for batch in self._data_loader:
            if "actions" in batch.keys():
                with at.disable_typechecking():
                    yield _model.Observation.from_dict(batch), batch["actions"]
            elif "action" in batch.keys():
                # Backward compatibility: support old 'action' key
                with at.disable_typechecking():
                    yield _model.Observation.from_dict(batch), batch["action"]
            else:
                raise ValueError(f"'actions' or 'action' not found in batch keys: {batch.keys()}")

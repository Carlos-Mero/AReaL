# SPDX-License-Identifier: Apache-2.0

import random
from collections.abc import Callable, Iterator
from typing import Any

from datasets import Dataset
from torch.utils.data import DistributedSampler, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api.cli_args import ValidDatasetConfig, _DatasetConfig
from areal.dataset.arena_stream import ArenaStreamDataset
from areal.dataset.mopd import is_remote_dataset
from areal.utils.arena_stream_dataloader import ArenaStreamDataLoader


def create_dataloader(
    dataset,
    rank: int,
    world_size: int,
    dataset_config: _DatasetConfig,
    collate_fn: Callable | None = None,
    *,
    eval_k: int | None = None,
    seed: int = 0,
) -> StatefulDataLoader | ArenaStreamDataLoader:
    """Create a stateful dataloader for a dataset with distributed sampler.

    Args:
        dataset: The dataset to create a dataloader for.
        rank: The rank of the process.
        world_size: The world size.
        dataset_config: The dataset config.
        collate_fn: The collate function to use.
        eval_k: Number of RL evaluation attempts per prompt. Unless full evaluation
            is requested, select a fixed subset with floor(len(dataset) / eval_k) prompts.
        seed: Shared experiment seed used to choose that subset before sharding.
    """
    if dataset_config.batch_size % world_size != 0:
        raise ValueError(
            f"batch size({dataset_config.batch_size}) must be divisible by world_size({world_size})!"
        )

    from areal.infra.data_service.rdataset import _PrefetchAwareSampler

    drop_sampler_last = True
    if isinstance(dataset_config, ValidDatasetConfig):
        drop_sampler_last = False

    arena_stream_dataset = None
    if isinstance(dataset, ArenaStreamDataset):
        if isinstance(dataset_config, ValidDatasetConfig):
            dataset = dataset.dataset
        else:
            if world_size != 1 or rank != 0:
                raise ValueError(
                    "Arena stream replacement sampling requires a single rollout controller"
                )
            if collate_fn is not None:
                raise ValueError(
                    "Arena stream replacement sampling requires the default list collator"
                )
            arena_stream_dataset = dataset
            dataset = dataset.streams

    remote_dataset = is_remote_dataset(dataset)
    full_eval = (
        isinstance(dataset_config, ValidDatasetConfig)
        and dataset_config.force_full_dataset
    )
    if eval_k is not None and not full_eval:
        sampler = _PassAtKSampler(dataset, eval_k, seed, rank, world_size)
    else:
        if remote_dataset and isinstance(dataset_config, ValidDatasetConfig):
            sampler_cls = _PrefetchAwareEvalSampler
        elif remote_dataset:
            sampler_cls = _PrefetchAwareSampler
        elif isinstance(dataset_config, ValidDatasetConfig):
            sampler_cls = EvalDistributedSampler
        else:
            sampler_cls = DistributedSampler
        sampler = sampler_cls(
            dataset,
            world_size,
            rank,
            shuffle=dataset_config.shuffle,
            drop_last=drop_sampler_last,
        )

    dataloader = StatefulDataLoader(
        dataset,
        batch_size=dataset_config.batch_size // world_size,
        sampler=sampler,
        drop_last=dataset_config.drop_last and eval_k is None and not full_eval,
        num_workers=dataset_config.num_workers,
        collate_fn=collate_fn or (lambda x: x),
    )
    if arena_stream_dataset is not None:
        return ArenaStreamDataLoader(
            arena_stream_dataset, dataloader, shuffle=dataset_config.shuffle
        )
    return dataloader


class _PassAtKSampler(Sampler[int]):
    """One fixed, disjoint shard of the experiment's pass@k validation subset."""

    def __init__(
        self, dataset: Any, k: int, seed: int, rank: int, world_size: int
    ) -> None:
        size = len(dataset)
        if size < k:
            raise ValueError(
                f"evaluator.k ({k}) exceeds the validation dataset size ({size}); "
                "the pass@k subset would be empty"
            )
        indices = random.Random(seed).sample(range(size), size // k)
        self.indices = indices[rank::world_size]
        self.remote_dataset = dataset if is_remote_dataset(dataset) else None

    def __iter__(self) -> Iterator[int]:
        if self.remote_dataset is not None:
            self.remote_dataset._start_prefetch(self.indices)
        yield from self.indices

    def __len__(self) -> int:
        return len(self.indices)


class EvalDistributedSampler(DistributedSampler):
    r"""A DistributedSampler specifically designed for evaluation (Validation/Testing).

    Unlike the standard :class:`~torch.utils.data.DistributedSampler`, this sampler
    **does not pad** the dataset to make it evenly divisible by the number of replicas.

    In the standard implementation, extra indices are added to ensure every rank has
    the exact same `num_samples`. While useful for training (synchronized batch sizes),
    this causes some validation samples to be evaluated twice, leading to biased metrics
    (e.g., inaccurate accuracy or loss).

    **Key Behaviors:**
    1. **Exact Evaluation:** Ensures every sample in the dataset is evaluated exactly
       once across the entire cluster.
    2. **Uneven Split:** Ranks may receive different amounts of data (difference is at most 1).
       For example, if N=10 and Replicas=3, ranks get [4, 3, 3] samples respectively,
       instead of [4, 4, 4] with padding.
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        super().__init__(dataset, num_replicas, rank, shuffle, seed, drop_last)

        if not drop_last:
            self.total_size = len(dataset)

        if self.rank + (self.num_samples - 1) * self.num_replicas >= self.total_size:
            self.num_samples -= 1


class _PrefetchAwareEvalSampler(EvalDistributedSampler):
    def __init__(self, dataset: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(dataset, *args, **kwargs)
        self._rdataset = dataset

    def __iter__(self) -> Iterator[int]:
        # Only prefetch the dataset currently being evaluated, on every round.
        indices = list(super().__iter__())
        self._rdataset._start_prefetch(indices)
        yield from indices

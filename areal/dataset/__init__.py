# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from typing import TYPE_CHECKING, Optional

from areal.api.cli_args import ValidDatasetConfig, _DatasetConfig
from areal.dataset.mopd import (
    ROUTE_METADATA_KEY,
    DatasetRoute,
    MOPDDataset,
    RoutedDataset,
    get_mopd_dataset,
    get_routed_dataset,
)
from areal.utils import logging

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

    from areal.infra.data_service.rdataset import RDataset

_DAPO_MATH_NAMES = ("dapo-math-17k", "dapo-math-unique-17k")
_MATH_LIGHTEVAL_PATH = "SevenAIGmbH/MATH-lighteval"
_MATHARENA_APEX_PATHS = ("MathArena/apex-shortlist", "MathArena/apex_2025")

VALID_DATASETS = [
    "gsm8k",
    _MATH_LIGHTEVAL_PATH,
    *_MATHARENA_APEX_PATHS,
    "clevr_count_70k",
    "geometry3k",
    "virl39k",
    "hh-rlhf",
    "torl_data",
    *_DAPO_MATH_NAMES,
    "swe_sft",
    "teacher_sft",
]

logger = logging.getLogger("Dataset")

# Matches "swe" only as a path token delimited by /, _, -, or . (e.g.
# "swe_data/", "swe-bench", "my_swe.jsonl") so that paths merely containing
# the trigram (e.g. "answer_sft", "/home/swetha/") fall through to the
# generic load-from-disk fallback instead of the SWE trajectory pipeline.
_SWE_PATH_PATTERN = re.compile(r"(?:^|[/_\-.])swe(?:[/_\-.]|$)")
_SWE_SFT_ARTIFACT_MARKER = ".areal_swe_sft.json"
_SWE_SFT_ARTIFACT_FORMAT = "areal.swe_sft.pretokenized"
_SWE_SFT_ARTIFACT_VERSION = 1


def is_dapo_math_17k_path(path: str) -> bool:
    normalized = path.lower().replace("_", "-")
    return any(name in normalized for name in _DAPO_MATH_NAMES)


def _is_swe_sft_artifact(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    try:
        with open(
            os.path.join(path, _SWE_SFT_ARTIFACT_MARKER), encoding="utf-8"
        ) as marker:
            metadata = json.load(marker)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("format") == _SWE_SFT_ARTIFACT_FORMAT
        and metadata.get("version") == _SWE_SFT_ARTIFACT_VERSION
    )


def _get_custom_dataset(
    path: str,
    type: str = "sft",
    split: str | None = None,
    max_length: int | None = None,
    tokenizer: Optional["PreTrainedTokenizerFast"] = None,
    processor: Optional["ProcessorMixin"] = None,
    data_worker_rank: int | None = None,
    data_worker_world_size: int | None = None,
    data_worker_cache_attempt_id: str | None = None,
    dual_answer_format: bool = False,
    **kwargs,
) -> "Dataset":
    if dual_answer_format:
        from .math_answer_format import prepare_dual_answer_dataset

        if type != "rl":
            raise ValueError("dual_answer_format requires a math RL dataset")
        # Apply the length limit once, after rendering the experimental prompt.
        source = _get_custom_dataset(
            path=path,
            type=type,
            split=split,
            tokenizer=tokenizer,
            processor=processor,
            data_worker_rank=data_worker_rank,
            data_worker_world_size=data_worker_world_size,
            data_worker_cache_attempt_id=data_worker_cache_attempt_id,
            **kwargs,
        )
        return prepare_dual_answer_dataset(source, tokenizer, max_length)

    if type == "teacher_sft":
        from .teacher_sft import get_teacher_sft_dataset

        return get_teacher_sft_dataset(
            path=path, split=split, tokenizer=tokenizer, max_length=max_length, **kwargs
        )
    if "gsm8k" in path and type == "sft":
        from .gsm8k import get_gsm8k_sft_dataset

        return get_gsm8k_sft_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif "gsm8k" in path and type == "rl":
        from .gsm8k import get_gsm8k_rl_dataset

        return get_gsm8k_rl_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif path == _MATH_LIGHTEVAL_PATH and type == "rl":
        from .competition_math import get_math_rl_dataset

        return get_math_rl_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif path in _MATHARENA_APEX_PATHS and type == "rl":
        from .matharena import get_matharena_rl_dataset

        return get_matharena_rl_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif "clevr_count_70k" in path and type == "sft":
        from .clevr_count_70k import get_clevr_count_70k_sft_dataset

        return get_clevr_count_70k_sft_dataset(
            path=path,
            split=split,
            processor=processor,
            max_length=max_length,
            **kwargs,
        )
    elif "clevr_count_70k" in path and type == "rl":
        from .clevr_count_70k import get_clevr_count_70k_rl_dataset

        return get_clevr_count_70k_rl_dataset(
            path=path,
            split=split,
            processor=processor,
            max_length=max_length,
            **kwargs,
        )
    elif "geometry3k" in path and type == "sft":
        from .geometry3k import get_geometry3k_sft_dataset

        return get_geometry3k_sft_dataset(
            path=path,
            split=split,
            processor=processor,
            max_length=max_length,
            **kwargs,
        )
    elif "geometry3k" in path and type == "rl":
        from .geometry3k import get_geometry3k_rl_dataset

        return get_geometry3k_rl_dataset(
            path=path,
            split=split,
            processor=processor,
            max_length=max_length,
            **kwargs,
        )
    elif "virl39k" in path.lower() and type == "rl":
        from .virl39k import get_virl39k_rl_dataset

        return get_virl39k_rl_dataset(
            path=path,
            split=split,
            processor=processor,
            max_length=max_length,
            **kwargs,
        )
    elif "hh-rlhf" in path and type == "rw":
        from .hhrlhf import get_hhrlhf_rw_dataset

        return get_hhrlhf_rw_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif "hh-rlhf" in path and type == "dpo":
        from .hhrlhf import get_hhrlhf_dpo_dataset

        return get_hhrlhf_dpo_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif "torl_data" in path and type == "rl":
        from .torl_data import get_torl_data_rl_dataset

        return get_torl_data_rl_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif type in ("rl", "sft") and is_dapo_math_17k_path(path):
        from .dapo_math_17k import (
            get_dapo_math_17k_rl_dataset,
            get_dapo_math_17k_sft_dataset,
        )

        loader = (
            get_dapo_math_17k_rl_dataset
            if type == "rl"
            else get_dapo_math_17k_sft_dataset
        )
        return loader(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            **kwargs,
        )
    elif (
        _SWE_PATH_PATTERN.search(path.lower()) or _is_swe_sft_artifact(path)
    ) and type == "sft":
        from .swe_sft import get_swe_sft_dataset

        return get_swe_sft_dataset(
            path=path,
            split=split,
            tokenizer=tokenizer,
            max_length=max_length,
            cache_rank=data_worker_rank,
            cache_world_size=data_worker_world_size,
            cache_attempt_id=data_worker_cache_attempt_id,
            **kwargs,
        )
    else:
        # Fallback: try loading as a generic HuggingFace dataset from disk.
        # This supports arbitrary datasets saved via dataset.save_to_disk().
        try:
            from datasets import DatasetDict, load_from_disk

            dataset = load_from_disk(path)
            if isinstance(dataset, DatasetDict):
                if split is not None:
                    if split in dataset:
                        return dataset[split]
                    available = list(dataset.keys())
                    raise ValueError(
                        f"Requested split '{split}' not found in DatasetDict at {path}. "
                        f"Available splits: {available}"
                    )
                available = list(dataset.keys())
                if available:
                    return dataset[available[0]]
                raise ValueError(f"Empty DatasetDict at {path}")
            return dataset
        except Exception as load_err:
            raise ValueError(
                f"Dataset {path} with split {split} and training type {type} is not supported. "
                f"Supported datasets are: {VALID_DATASETS}. "
                f"Also failed to load from disk: {load_err}"
            )


def get_custom_dataset(
    split: str | None = None,
    dataset_config: _DatasetConfig | None = None,
    tokenizer: Optional["PreTrainedTokenizerFast"] = None,
    processor: Optional["ProcessorMixin"] = None,
    **kwargs,
) -> "Dataset | RDataset | RoutedDataset":
    from areal.utils.environ import is_single_controller

    if dataset_config is not None and dataset_config.sources:
        return get_routed_dataset(
            dataset_config,
            tokenizer=tokenizer,
            processor=processor,
        )
    if dataset_config is not None and (
        not isinstance(dataset_config.path, str)
        or not dataset_config.path.strip()
        or not isinstance(dataset_config.type, str)
        or not dataset_config.type.strip()
    ):
        raise ValueError("dataset_config.path and dataset_config.type are required")

    # Configured loader kwargs apply to both the remote and the local path;
    # explicit call kwargs take precedence.
    dataset_kwargs = dict(getattr(dataset_config, "dataset_kwargs", None) or {})
    dataset_kwargs.update(kwargs)

    if (
        is_single_controller()
        and dataset_config is not None
        and dataset_config.scheduling_spec is not None
    ):
        from areal.infra.data_service.rdataset import RDataset

        return RDataset(
            path=dataset_config.path,
            type=dataset_config.type,
            split=split,
            max_length=dataset_config.max_length,
            dataset_kwargs=dataset_kwargs,
        )

    if dataset_config is not None:
        return _get_custom_dataset(
            path=dataset_config.path,
            type=dataset_config.type,
            split=split,
            max_length=dataset_config.max_length,
            tokenizer=tokenizer,
            processor=processor,
            **dataset_kwargs,
        )

    logger.warning("dataset_config is not provided")
    return _get_custom_dataset(
        split=split,
        tokenizer=tokenizer,
        processor=processor,
        **kwargs,
    )


def get_valid_dataset(
    dataset_config: ValidDatasetConfig | None,
    *,
    tokenizer: Optional["PreTrainedTokenizerFast"] = None,
    processor: Optional["ProcessorMixin"] = None,
    split: str | None = None,
) -> "Dataset | RDataset | RoutedDataset | None":
    """Load the optional unnamed validation set of a training recipe."""
    if dataset_config is None:
        return None
    return get_custom_dataset(
        split=split or dataset_config.split,
        dataset_config=dataset_config,
        tokenizer=tokenizer,
        processor=processor,
    )


__all__ = [
    "ROUTE_METADATA_KEY",
    "DatasetRoute",
    "MOPDDataset",
    "RoutedDataset",
    "VALID_DATASETS",
    "get_custom_dataset",
    "get_mopd_dataset",
    "get_routed_dataset",
    "get_valid_dataset",
    "is_dapo_math_17k_path",
]

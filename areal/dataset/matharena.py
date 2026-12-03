# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from datasets import Dataset, load_dataset

from areal.dataset.gsm8k import prepare_math_rl_dataset

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def get_matharena_rl_dataset(
    path: str,
    split: str | None,
    tokenizer: PreTrainedTokenizerBase | None,
    max_length: int | None = None,
) -> Dataset:
    """Format MathArena APEX problems and their short final answers for MathAgent."""
    dataset = load_dataset(path, split=split or "train").rename_column(
        "problem", "question"
    )
    # Math-Verify needs a math delimiter to parse the entire symbolic answer.
    dataset = dataset.map(lambda row: {"answer": rf"\boxed{{{row['answer']}}}"})
    return prepare_math_rl_dataset(dataset, tokenizer, max_length)

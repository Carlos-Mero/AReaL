# SPDX-License-Identifier: Apache-2.0

from datasets import Dataset, load_dataset

from areal.dataset.gsm8k import prepare_math_rl_dataset


def get_math_rl_dataset(
    path: str, split: str | None, tokenizer, max_length: int | None = None
) -> Dataset:
    """Load all seven MATH subjects and keep the worked solution for Math-Verify."""
    dataset = load_dataset(path, "default", split=split or "train")
    dataset = dataset.select_columns(["problem", "solution"]).rename_columns(
        {"problem": "question", "solution": "answer"}
    )
    return prepare_math_rl_dataset(dataset, tokenizer, max_length)

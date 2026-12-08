# SPDX-License-Identifier: Apache-2.0

from typing import Any

from datasets import Dataset

from areal.dataset.gsm8k import BOXED_ANSWER_SUFFIX
from areal.utils.hf_utils import apply_chat_template

DUAL_ANSWER_SYSTEM_PROMPT = (
    r"Put your final answer in exactly one of these two formats: "
    r"<answer>...</answer> or \boxed{...}. Both formats are equally valid."
)
_DAPO_STEP_INSTRUCTION = "Solve the following math problem step by step."
_DAPO_HEADER = (
    _DAPO_STEP_INSTRUCTION + " The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
_DAPO_FOOTER = '\n\nRemember to put your answer on its own line after "Answer:".'


def _format_messages(sample: dict[str, Any], column: str) -> dict[str, Any]:
    messages = sample.get("messages_chat") or sample["messages"]
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    result = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list) and all(
            part["type"] == "text" for part in content
        ):
            content = "".join(part["text"] for part in content)
        if msg["role"] == "user" and isinstance(content, str):
            content = content.removesuffix(BOXED_ANSWER_SUFFIX)
            # DAPO's original user message wraps the problem in two paragraphs
            # requesting an "Answer:" line. Keep its step-by-step instruction.
            if content.startswith(_DAPO_HEADER) and content.endswith(_DAPO_FOOTER):
                problem = content.removeprefix(_DAPO_HEADER).removesuffix(_DAPO_FOOTER)
                content = _DAPO_STEP_INSTRUCTION + "\n\n" + problem
        result.append({**msg, "content": content})

    if result and result[0]["role"] == "system":
        result[0]["content"] += "\n\n" + DUAL_ANSWER_SYSTEM_PROMPT
    else:
        result.insert(0, {"role": "system", "content": DUAL_ANSWER_SYSTEM_PROMPT})
    return {column: result}


def prepare_dual_answer_dataset(
    dataset: Dataset, tokenizer: Any, max_length: int | None
) -> Dataset:
    """Format the same conversation the single-turn MathAgent sends to inference."""
    column = "messages_chat" if "messages_chat" in dataset.column_names else "messages"
    dataset = dataset.map(_format_messages, fn_kwargs={"column": column})
    if max_length is None:
        return dataset
    if tokenizer is None:
        raise ValueError("tokenizer is required when max_length is set")

    def fits(sample: dict[str, Any]) -> bool:
        messages = sample[column]
        return (
            len(apply_chat_template(tokenizer, messages, add_generation_prompt=True))
            <= max_length
        )

    return dataset.filter(fits)

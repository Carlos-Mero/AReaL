# SPDX-License-Identifier: Apache-2.0

import re
from typing import Literal

AnswerFormat = Literal["boxed", "answer_tag", "other"]
_TOKEN = re.compile(r"\\boxed\s*\{|<answer>|</answer>|\\.|[{}]")


def extract_final_answer(completion: str | None) -> tuple[AnswerFormat, str]:
    """Select the last outer answer wrapper, ignoring reasoning and escaped braces."""
    text = (completion or "").rsplit("</think>", 1)[-1].partition("<think>")[0]
    kind: AnswerFormat = "other"
    payload = ""
    start = 0
    depth = 0
    for token in _TOKEN.finditer(text):
        value = token.group()
        if depth == 0:
            if value == "<answer>":
                kind = "answer_tag"
            elif value.startswith(r"\boxed"):
                kind = "boxed"
            else:
                continue
            depth = 1
            start = token.end()
            payload = ""
            continue

        if kind == "answer_tag":
            if value == "<answer>":
                depth += 1
            elif value == "</answer>":
                depth -= 1
        elif value == "{" or value.startswith(r"\boxed"):
            depth += 1
        elif value == "}":
            depth -= 1
        if depth == 0:
            payload = text[start : token.start()].strip()
    if not payload:
        return "other", ""
    return kind, payload

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from areal.api.cli_args import GRPOConfig


@dataclass
class MathRLConfig(GRPOConfig):
    """Single-turn math RL with an optional final-answer format experiment."""

    dual_answer_format: bool = False

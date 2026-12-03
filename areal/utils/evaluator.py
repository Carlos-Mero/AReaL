# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Callable
from typing import Any

import torch

from areal.api import FinetuneSpec
from areal.api.cli_args import EvaluatorConfig
from areal.infra.rpc.rtensor import RTensor, clear_fetch_buffer, flatten_shard_ids
from areal.infra.workflow_context import eval_stat_scope
from areal.utils import stats_tracker, timeutil
from areal.utils.data import RolloutGroup


def record_pass_at_k(
    results: list[dict[str, Any] | None], k: int, *, dataset_name: str | None = None
) -> None:
    """Record one unbiased pass@j estimate per prompt, counting missing slots as failures."""
    successes = [0] * len(results)
    # An agent can export multiple tensor rows per attempt. Prefer its explicit
    # episode reward and fetch only the small reward tensors needed as fallbacks.
    missing: dict[int, list[tuple[int, int]]] = {}
    row_rewards: dict[int, torch.Tensor | RTensor] = {}
    for index, result in enumerate(results):
        if result is None:
            continue
        group = result.get("rollout_group")
        if not isinstance(group, RolloutGroup):
            raise ValueError("pass@k requires per-rollout outcome rewards")
        if len(group.row_counts) > k:
            raise ValueError(
                "Evaluation returned more logical rollouts than evaluator.k"
            )
        raw = group.original_rewards or group.rewards
        offset = 0
        for size, original, reward in zip(
            group.row_counts, raw, group.rewards, strict=True
        ):
            reference = original if original is not None else reward
            if reference is None:
                missing.setdefault(index, []).append((offset, offset + size))
            else:
                successes[index] += int(reference > 0)
            offset += size
        if index in missing:
            rewards = result.get("original_rewards", result.get("rewards"))
            if not isinstance(rewards, (torch.Tensor, RTensor)) or rewards.shape != (
                offset,
            ):
                raise ValueError("pass@k requires a scalar outcome reward per rollout")
            row_rewards[index] = rewards

    try:
        local_rewards = RTensor.localize(row_rewards)
    finally:
        clear_fetch_buffer(flatten_shard_ids(row_rewards))
    for index, spans in missing.items():
        values = local_rewards[index].tolist()
        for start, end in spans:
            rows = values[start:end]
            passed = rows[0] > 0
            if any(not math.isfinite(r) or (r > 0) != passed for r in rows):
                raise ValueError(
                    "Split rollout rows need matching outcomes or an explicit "
                    "rollout_reward for pass@k"
                )
            successes[index] += int(passed)

    cutoffs = [1 << i for i in range(k.bit_length())]
    if cutoffs[-1] != k:
        cutoffs.append(k)
    totals = {j: math.comb(k, j) for j in cutoffs}
    tracker = stats_tracker.get(eval_stat_scope(dataset_name))
    for correct in successes:
        tracker.scalar(
            **{
                f"pass@{j}": 1.0 - math.comb(k - correct, j) / total
                for j, total in totals.items()
            }
        )


class Evaluator:
    def __init__(self, config: EvaluatorConfig, ft_spec: FinetuneSpec):
        self.config = config
        self.ft_sepc = ft_spec
        self._eval_before_train_pending = config.eval_before_train
        self.freq_ctl = timeutil.EpochStepTimeFreqCtl(
            freq_epoch=config.freq_epochs,
            freq_step=config.freq_steps,
            freq_sec=config.freq_secs,
        )

    def state_dict(self):
        return self.freq_ctl.state_dict()

    def load_state_dict(self, state_dict):
        # Checkpoints written by the original eval_before_train implementation may
        # still carry a deferred initial trigger. Loading a checkpoint is a resume,
        # so that trigger must not be interpreted as a version-zero evaluation.
        state_dict = {
            **state_dict,
            "epoch": {**state_dict["epoch"], "initial_value": False},
        }
        self.freq_ctl.load_state_dict(state_dict)
        self._eval_before_train_pending = False

    def evaluate_before_train(self, evaluate_fn: Callable[[], None] | None) -> bool:
        """Run the configured initial evaluation without advancing its cadence.

        Passing ``None`` consumes the one-shot opportunity when evaluation inputs
        are unavailable, preventing a later trained model from being mislabeled as
        the initial baseline. A callback failure leaves the opportunity pending.
        """
        if not self._eval_before_train_pending:
            return False
        if evaluate_fn is None:
            self._eval_before_train_pending = False
            return False
        evaluate_fn()
        self._eval_before_train_pending = False
        return True

    def evaluate(
        self,
        evaluate_fn: Callable,
        epoch: int,
        step: int,
        global_step: int,
    ):
        if not self.freq_ctl.check(
            epochs=int(step == self.ft_sepc.steps_per_epoch - 1), steps=1
        ):
            return
        evaluate_fn()

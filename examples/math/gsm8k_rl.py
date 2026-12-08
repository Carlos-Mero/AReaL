import sys
from dataclasses import dataclass

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.dataset import get_custom_dataset, get_valid_dataset
from areal.utils.hf_utils import load_hf_tokenizer


@dataclass
class MathRLConfig(GRPOConfig):
    """Single-turn math RL with an optional final-answer format experiment."""

    dual_answer_format: bool = False


def main(args):
    config, _ = load_expr_config(args, MathRLConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    if config.dual_answer_format:
        for dataset in (
            config.train_dataset,
            config.valid_dataset,
            *config.valid_datasets.values(),
        ):
            if dataset is not None:
                dataset.dataset_kwargs["dual_answer_format"] = True

    train_dataset = get_custom_dataset(
        split=config.train_dataset.split,
        dataset_config=config.train_dataset,
        tokenizer=tokenizer,
    )
    valid_dataset = get_valid_dataset(config.valid_dataset, tokenizer=tokenizer)

    workflow_kwargs = dict(
        dual_answer_format=config.dual_answer_format,
        temperature=config.gconfig.temperature,
        top_p=config.gconfig.top_p,
        max_tokens=config.gconfig.max_tokens,
        max_completion_tokens=config.gconfig.max_new_tokens,
    )
    eval_workflow_kwargs = workflow_kwargs.copy()
    eval_workflow_kwargs["temperature"] = 0.6

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="areal.workflow.openai.math_agent.MathAgent",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="areal.workflow.openai.math_agent.MathAgent",
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])

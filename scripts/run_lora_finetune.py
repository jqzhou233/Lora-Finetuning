from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run custom LoRA fine-tuning on a GLUE task.")
    parser.add_argument("--task", required=True, choices=["mrpc", "cola", "stsb"])
    parser.add_argument("--model-name", default="FacebookAI/roberta-base")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--disable-tqdm", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=["query", "value"],
        help="Linear module names inside RoBERTa attention to wrap with LoRA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from lora_finetuning.config import TrainingConfig
    from lora_finetuning.tasks import get_task_spec
    from lora_finetuning.trainer import run_experiment

    config = TrainingConfig(
        task_name=args.task,
        method="lora",
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        max_length=args.max_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
        disable_tqdm=args.disable_tqdm,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=tuple(args.lora_target_modules),
    )
    summary = run_experiment(config)
    metric_key = get_task_spec(summary["task_name"]).metric_name
    metric_value = summary["best_metrics"][metric_key]
    print(
        f"Finished LoRA fine-tuning for {summary['task_name']} | "
        f"{metric_key}={metric_value:.4f} | "
        f"trainable={summary['trainable_parameters']:,}"
    )


if __name__ == "__main__":
    main()

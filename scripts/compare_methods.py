from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare full fine-tuning and LoRA across GLUE tasks.")
    parser.add_argument("--tasks", nargs="+", default=["mrpc", "cola", "stsb"], choices=["mrpc", "cola", "stsb"])
    parser.add_argument("--model-name", default="FacebookAI/roberta-base")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--full-learning-rate", type=float, default=2e-5)
    parser.add_argument("--lora-learning-rate", type=float, default=4e-4)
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
    return parser.parse_args()


def build_config(
    args: argparse.Namespace,
    task_name: str,
    method: str,
) -> object:
    from lora_finetuning.config import TrainingConfig

    learning_rate = args.full_learning_rate if method == "full" else args.lora_learning_rate
    return TrainingConfig(
        task_name=task_name,
        method=method,
        output_dir=Path(args.output_dir),
        model_name=args.model_name,
        max_length=args.max_length,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=learning_rate,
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
    )


def format_markdown_table(rows: list[dict[str, object]]) -> str:
    header = "| Task | Method | Metric | Score | Trainable Params | Ratio |\n"
    header += "| --- | --- | --- | ---: | ---: | ---: |\n"
    body_lines = []
    for row in rows:
        body_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["method"]),
                    str(row["metric"]),
                    f"{row['score']:.4f}",
                    f"{row['trainable_parameters']:,}",
                    f"{row['trainable_parameter_ratio']:.4%}",
                ]
            )
            + " |"
        )
    return header + "\n".join(body_lines) + "\n"


def main() -> None:
    args = parse_args()

    from lora_finetuning.tasks import get_task_spec
    from lora_finetuning.trainer import run_experiment

    rows: list[dict[str, object]] = []

    for task_name in args.tasks:
        for method in ("full", "lora"):
            summary = run_experiment(build_config(args, task_name, method))
            task = get_task_spec(task_name)
            rows.append(
                {
                    "task": task_name,
                    "method": method,
                    "metric": task.metric_name,
                    "score": summary["best_metrics"][task.metric_name],
                    "trainable_parameters": summary["trainable_parameters"],
                    "trainable_parameter_ratio": summary["trainable_parameter_ratio"],
                }
            )

    report_dir = Path(args.output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    markdown = format_markdown_table(rows)
    with (report_dir / "comparison.md").open("w", encoding="utf-8") as handle:
        handle.write(markdown)

    print(markdown)


if __name__ == "__main__":
    main()

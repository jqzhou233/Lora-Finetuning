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
    parser = argparse.ArgumentParser(description="Evaluate a saved full or LoRA checkpoint.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--method", required=True, choices=["full", "lora"])
    parser.add_argument("--task", default=None, choices=["mrpc", "cola", "stsb"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--disable-tqdm", action="store_true")
    return parser.parse_args()


def load_metadata(checkpoint_dir: Path) -> dict[str, object]:
    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_config_from_metadata(
    checkpoint_dir: Path,
    method: str,
    metadata: dict[str, object],
    task_override: str | None,
    device: str | None,
    disable_tqdm: bool,
) -> TrainingConfig:
    from lora_finetuning.config import TrainingConfig

    saved_config = dict(metadata.get("config", {}))
    task_name = task_override or str(metadata.get("task_name"))
    if not task_name:
        raise ValueError("Could not determine task name. Pass --task explicitly.")

    target_modules = saved_config.get("lora_target_modules", ["query", "value"])
    return TrainingConfig(
        task_name=task_name,
        method=method,
        output_dir=checkpoint_dir.parent.parent if checkpoint_dir.parent.parent.exists() else checkpoint_dir,
        model_name=str(saved_config.get("model_name", metadata.get("model_name", "FacebookAI/roberta-base"))),
        max_length=int(saved_config.get("max_length", 128)),
        train_batch_size=int(saved_config.get("train_batch_size", 16)),
        eval_batch_size=int(saved_config.get("eval_batch_size", 32)),
        learning_rate=float(saved_config.get("learning_rate", 2e-5)),
        weight_decay=float(saved_config.get("weight_decay", 0.01)),
        num_epochs=int(saved_config.get("num_epochs", 3)),
        warmup_ratio=float(saved_config.get("warmup_ratio", 0.06)),
        gradient_accumulation_steps=int(saved_config.get("gradient_accumulation_steps", 1)),
        max_grad_norm=float(saved_config.get("max_grad_norm", 1.0)),
        seed=int(saved_config.get("seed", 42)),
        num_workers=int(saved_config.get("num_workers", 0)),
        device=device,
        disable_tqdm=disable_tqdm,
        lora_rank=int(saved_config.get("lora_rank", 8)),
        lora_alpha=float(saved_config.get("lora_alpha", 16.0)),
        lora_dropout=float(saved_config.get("lora_dropout", 0.0)),
        lora_target_modules=tuple(target_modules),
    )


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from lora_finetuning.data import build_dataloaders
    from lora_finetuning.tasks import get_task_spec
    from lora_finetuning.trainer import create_model, evaluate, infer_device

    checkpoint_dir = Path(args.checkpoint_dir)
    metadata = load_metadata(checkpoint_dir)
    config = build_config_from_metadata(
        checkpoint_dir=checkpoint_dir,
        method=args.method,
        metadata=metadata,
        task_override=args.task,
        device=args.device,
        disable_tqdm=args.disable_tqdm,
    )
    task = get_task_spec(config.task_name)
    device = infer_device(config)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    data_bundle = build_dataloaders(config, task, tokenizer=tokenizer)

    if args.method == "full":
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    else:
        model, _ = create_model(config, config.task_name)
        state_dict = torch.load(checkpoint_dir / "adapter_state.pt", map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    metrics = evaluate(model, data_bundle.eval_loader, device, config.task_name)
    primary_metric = task.metric_name
    print(
        f"Evaluation for {config.method}:{config.task_name} | "
        f"{primary_metric}={metrics[primary_metric]:.4f} | "
        f"loss={metrics['loss']:.4f}"
    )


if __name__ == "__main__":
    main()

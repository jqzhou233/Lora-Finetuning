from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from .config import TrainingConfig
from .data import build_dataloaders
from .lora import apply_lora, freeze_all_parameters, mark_lora_and_classifier_trainable, trainable_state_dict
from .metrics import compute_task_metrics
from .tasks import get_task_spec


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_device(config: TrainingConfig) -> torch.device:
    if config.device:
        return torch.device(config.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return trainable_params, total_params


def create_model(config: TrainingConfig, task_name: str) -> tuple[torch.nn.Module, list[str]]:
    task = get_task_spec(task_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=task.num_labels,
    )
    if task.is_regression:
        model.config.problem_type = "regression"

    replaced_modules: list[str] = []
    if config.method == "lora":
        freeze_all_parameters(model)
        replaced_modules = apply_lora(
            model=model,
            target_modules=config.lora_target_modules,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
        )
        mark_lora_and_classifier_trainable(model)

    return model, replaced_modules


def build_optimizer(model: torch.nn.Module, config: TrainingConfig) -> AdamW:
    no_decay = ("bias", "LayerNorm.weight")
    parameter_groups = [
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and not any(key in name for key in no_decay)
            ],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [
                parameter
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and any(key in name for key in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    return AdamW(parameter_groups, lr=config.learning_rate)


def evaluate(
    model: torch.nn.Module,
    eval_loader: torch.utils.data.DataLoader,
    device: torch.device,
    task_name: str,
) -> dict[str, float]:
    task = get_task_spec(task_name)
    model.eval()

    losses: list[float] = []
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    with torch.no_grad():
        for batch in eval_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            losses.append(outputs.loss.item())

            logits = outputs.logits.detach().cpu().numpy()
            batch_labels = batch["labels"].detach().cpu().numpy()
            if task.is_regression:
                batch_predictions = np.atleast_1d(logits.squeeze(-1))
            else:
                batch_predictions = np.atleast_1d(logits.argmax(axis=-1))

            predictions.append(np.asarray(batch_predictions))
            labels.append(np.atleast_1d(np.asarray(batch_labels)))

    prediction_array = np.concatenate(predictions)
    label_array = np.concatenate(labels)
    metrics = compute_task_metrics(task, prediction_array, label_array)
    metrics["loss"] = float(sum(losses) / max(len(losses), 1))
    return metrics


def save_best_checkpoint(
    model: torch.nn.Module,
    tokenizer,
    config: TrainingConfig,
    checkpoint_dir: Path,
    metrics: dict[str, float],
    replaced_modules: list[str],
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(checkpoint_dir)

    metadata = {
        "method": config.method,
        "task_name": config.task_name,
        "model_name": config.model_name,
        "metrics": metrics,
        "replaced_modules": replaced_modules,
        "config": config.to_dict(),
    }

    if config.method == "full":
        model.save_pretrained(checkpoint_dir)
    else:
        torch.save(trainable_state_dict(model), checkpoint_dir / "adapter_state.pt")
        with (checkpoint_dir / "adapter_config.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    with (checkpoint_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def run_experiment(config: TrainingConfig) -> dict[str, object]:
    task = get_task_spec(config.task_name)
    device = infer_device(config)
    set_seed(config.seed)

    data_bundle = build_dataloaders(config, task)
    model, replaced_modules = create_model(config, task.name)
    model.to(device)

    optimizer = build_optimizer(model, config)
    updates_per_epoch = (len(data_bundle.train_loader) + config.gradient_accumulation_steps - 1) // config.gradient_accumulation_steps
    total_training_steps = updates_per_epoch * config.num_epochs
    warmup_steps = int(total_training_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    trainable_params, total_params = count_parameters(model)

    best_score = float("-inf")
    best_epoch = -1
    best_metrics: dict[str, float] = {}

    run_dir = config.output_dir / config.method / config.task_name
    checkpoint_dir = run_dir / "best_checkpoint"
    run_dir.mkdir(parents=True, exist_ok=True)

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        progress = tqdm(
            enumerate(data_bundle.train_loader, start=1),
            total=len(data_bundle.train_loader),
            disable=config.disable_tqdm,
            desc=f"{config.method}:{config.task_name} epoch {epoch}/{config.num_epochs}",
        )

        for step, batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / config.gradient_accumulation_steps
            loss.backward()
            epoch_loss += outputs.loss.item()

            should_step = (
                step % config.gradient_accumulation_steps == 0
                or step == len(data_bundle.train_loader)
            )
            if should_step:
                clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(loss=f"{outputs.loss.item():.4f}")

        eval_metrics = evaluate(model, data_bundle.eval_loader, device, task.name)
        eval_metrics["train_loss"] = float(epoch_loss / max(len(data_bundle.train_loader), 1))
        score = eval_metrics[task.metric_name]

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = eval_metrics
            save_best_checkpoint(
                model=model,
                tokenizer=data_bundle.tokenizer,
                config=config,
                checkpoint_dir=checkpoint_dir,
                metrics=best_metrics,
                replaced_modules=replaced_modules,
            )

    summary = {
        "task_name": task.name,
        "method": config.method,
        "model_name": config.model_name,
        "device": str(device),
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_parameter_ratio": trainable_params / total_params,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "replaced_modules": replaced_modules,
        "config": config.to_dict(),
    }

    with (run_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary

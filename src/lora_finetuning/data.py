from __future__ import annotations

from dataclasses import dataclass

import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

from .config import TrainingConfig
from .tasks import TaskSpec


@dataclass(slots=True)
class DataBundle:
    tokenizer: PreTrainedTokenizerBase
    train_loader: DataLoader
    eval_loader: DataLoader
    raw_datasets: DatasetDict


class GlueCollator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, is_regression: bool) -> None:
        self.tokenizer = tokenizer
        self.is_regression = is_regression
        self.base_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding="longest",
            return_tensors="pt",
        )

    def __call__(self, features: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        labels = [feature["labels"] for feature in features]
        model_features = [{k: v for k, v in feature.items() if k != "labels"} for feature in features]
        batch = self.base_collator(model_features)
        batch.pop("token_type_ids", None)
        label_dtype = torch.float if self.is_regression else torch.long
        batch["labels"] = torch.tensor(labels, dtype=label_dtype)
        return batch


def build_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_dataloaders(
    config: TrainingConfig,
    task: TaskSpec,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> DataBundle:
    tokenizer = tokenizer or build_tokenizer(config.model_name)
    dataset = load_dataset("glue", task.name)
    first_key, second_key = task.text_keys

    def tokenize_batch(batch: dict[str, list[object]]) -> dict[str, object]:
        if second_key is None:
            encoded = tokenizer(
                batch[first_key],
                truncation=True,
                max_length=config.max_length,
                return_token_type_ids=False,
            )
        else:
            encoded = tokenizer(
                batch[first_key],
                batch[second_key],
                truncation=True,
                max_length=config.max_length,
                return_token_type_ids=False,
            )

        encoded["labels"] = batch["label"]
        return encoded

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc=f"Tokenizing GLUE/{task.name}",
    )

    collator = GlueCollator(tokenizer=tokenizer, is_regression=task.is_regression)
    train_loader = DataLoader(
        tokenized["train"],
        batch_size=config.train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=config.num_workers,
    )
    eval_loader = DataLoader(
        tokenized[task.validation_split],
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=config.num_workers,
    )

    return DataBundle(
        tokenizer=tokenizer,
        train_loader=train_loader,
        eval_loader=eval_loader,
        raw_datasets=dataset,
    )

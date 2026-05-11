from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can only wrap nn.Linear modules")
        if rank < 0:
            raise ValueError("LoRA rank must be non-negative")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 0.0
        self.dropout = nn.Dropout(dropout)

        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

        if rank > 0:
            self.lora_A = nn.Parameter(torch.empty(rank, base_layer.in_features))
            self.lora_B = nn.Parameter(torch.empty(base_layer.out_features, rank))
            self.reset_parameters()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def reset_parameters(self) -> None:
        if self.rank == 0:
            return
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(inputs)
        if self.rank == 0:
            return result

        update = F.linear(self.dropout(inputs), self.lora_A)
        update = F.linear(update, self.lora_B)
        return result + (update * self.scaling)

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling}"


def freeze_all_parameters(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def unfreeze_classifier_head(model: nn.Module) -> None:
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        return
    for parameter in classifier.parameters():
        parameter.requires_grad = True


def mark_lora_and_classifier_trainable(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            parameter.requires_grad = True
    unfreeze_classifier_head(model)


def apply_lora(
    model: nn.Module,
    target_modules: tuple[str, ...],
    rank: int,
    alpha: float,
    dropout: float,
) -> list[str]:
    replaced_modules: list[str] = []

    def _replace(module: nn.Module, prefix: str = "") -> None:
        for child_name, child_module in module.named_children():
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child_module, nn.Linear) and child_name in target_modules:
                setattr(
                    module,
                    child_name,
                    LoRALinear(
                        base_layer=child_module,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                    ),
                )
                replaced_modules.append(full_name)
            else:
                _replace(child_module, full_name)

    _replace(model)
    return replaced_modules


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

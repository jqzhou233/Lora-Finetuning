from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    task_name: str
    method: str
    output_dir: Path
    model_name: str = "FacebookAI/roberta-base"
    max_length: int = 128
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    warmup_ratio: float = 0.06
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    seed: int = 42
    num_workers: int = 0
    device: str | None = None
    disable_tqdm: bool = False
    save_best_only: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = field(default_factory=lambda: ("query", "value"))

    def __post_init__(self) -> None:
        self.task_name = self.task_name.lower()
        self.method = self.method.lower()
        self.output_dir = Path(self.output_dir)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data

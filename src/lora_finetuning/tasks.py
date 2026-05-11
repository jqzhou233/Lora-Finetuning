from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    text_keys: tuple[str, str | None]
    metric_name: str
    num_labels: int
    is_regression: bool = False
    validation_split: str = "validation"


TASK_SPECS: dict[str, TaskSpec] = {
    "cola": TaskSpec(
        name="cola",
        text_keys=("sentence", None),
        metric_name="matthews_correlation",
        num_labels=2,
    ),
    "mrpc": TaskSpec(
        name="mrpc",
        text_keys=("sentence1", "sentence2"),
        metric_name="accuracy",
        num_labels=2,
    ),
    "stsb": TaskSpec(
        name="stsb",
        text_keys=("sentence1", "sentence2"),
        metric_name="pearson_correlation",
        num_labels=1,
        is_regression=True,
    ),
}


def get_task_spec(task_name: str) -> TaskSpec:
    key = task_name.lower()
    if key not in TASK_SPECS:
        supported = ", ".join(sorted(TASK_SPECS))
        raise ValueError(f"Unsupported task '{task_name}'. Expected one of: {supported}")
    return TASK_SPECS[key]

# LoRA Fine-Tuning

This repo contains two end-to-end RoBERTa pipelines for the CS1460 LoRA fine-tuning project:

- Full fine-tuning on GLUE `mrpc`, `cola`, and `stsb`
- Custom LoRA fine-tuning implemented from scratch without PEFT or Hugging Face's built-in LoRA layers

The defaults are aligned with the handout and FAQ:

- Base model: `FacebookAI/roberta-base`
- Tasks: `mrpc`, `cola`, `stsb`
- Validation metrics:
  - `mrpc`: accuracy
  - `cola`: Matthews correlation
  - `stsb`: Pearson correlation
- Course-friendly sequence length: `128`
- LoRA default epochs: `3`

## Project Layout

- `scripts/run_full_finetune.py`: run standard full fine-tuning
- `scripts/run_lora_finetune.py`: run the custom LoRA pipeline
- `scripts/evaluate_checkpoint.py`: reload a saved checkpoint and run validation evaluation
- `scripts/compare_methods.py`: run both methods across multiple tasks and write a comparison table
- `src/lora_finetuning/`: shared training, data, metrics, and custom LoRA code

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Run full fine-tuning on MRPC:

```bash
python scripts/run_full_finetune.py --task mrpc
```

Run custom LoRA fine-tuning on MRPC:

```bash
python scripts/run_lora_finetune.py --task mrpc
```

Run both methods across all handout tasks:

```bash
python scripts/compare_methods.py --tasks mrpc cola stsb
```

Evaluate a saved LoRA checkpoint:

```bash
python scripts/evaluate_checkpoint.py \
  --method lora \
  --checkpoint-dir runs/lora/mrpc/best_checkpoint
```

Outputs are written under `runs/` by default. Each run saves:

- `training_summary.json`
- `best_checkpoint/`
- `comparison.md` and `comparison.json` for the multi-run comparison script

## Handout Notes Reflected Here

- LoRA is implemented manually in [`src/lora_finetuning/lora.py`](src/lora_finetuning/lora.py)
- The code does not use PEFT or any built-in Hugging Face LoRA module
- The LoRA path runs adapters at inference time through the forward pass
- The training and evaluation pipeline is shared across `mrpc`, `cola`, and `stsb`

## Default Hyperparameters

Full fine-tuning defaults:

- `epochs=3`
- `train_batch_size=16`
- `eval_batch_size=32`
- `learning_rate=2e-5`
- `weight_decay=0.01`
- `max_length=128`

LoRA defaults:

- `epochs=3`
- `train_batch_size=16`
- `eval_batch_size=32`
- `learning_rate=4e-4`
- `weight_decay=0.01`
- `rank=8`
- `alpha=16`
- `dropout=0.0`
- target modules: `query,value`

These settings are intentionally lighter than the original paper's longer GLUE sweeps so the repo matches the course handout constraints.

## Target Results From The Handout

The highlighted RoBERTa-base table entries in the handout give approximate targets:

- Full fine-tuning: `MRPC 90.2`, `CoLA 63.6`, `STS-B 91.2`
- LoRA: `MRPC 89.7`, `CoLA 63.4`, `STS-B 91.5`

You should not expect exact reproduction on every run, but these are good reference points.

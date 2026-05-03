"""
QLoRA fine-tuning script for the roman-agent personal AI.

Uses Unsloth for fast, memory-efficient LoRA training on top of
Llama 3.1 8B Instruct. Reads training_data.jsonl, applies LoRA
adapters, trains, and saves the merged weights to ../model/.

Usage:
    pip install -r ../requirements.txt
    python train.py
    python train.py --config ../training/config.yaml  # custom config path
"""

import argparse
import json
import os
import yaml
from pathlib import Path

import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_training_data(jsonl_path: str) -> Dataset:
    records = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"Loaded {len(records)} training examples from {jsonl_path}")
    return Dataset.from_list(records)


def format_chat_example(example: dict, tokenizer, system_prompt: str) -> dict:
    """Convert a prompt/response pair into the model's chat template format."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["response"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    system_prompt = cfg.get("chat_template", {}).get("system_prompt", "You are a helpful assistant.")

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load base model with Unsloth's 4-bit quantisation ──────────────────
    print(f"Loading base model: {model_cfg['base']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["base"],
        max_seq_length=model_cfg["max_seq_length"],
        dtype=None,          # Unsloth auto-detects best dtype
        load_in_4bit=True,
    )

    # Apply Llama 3 chat template so conversations are formatted correctly
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3")

    # ── Apply LoRA adapters ─────────────────────────────────────────────────
    print("Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",  # memory efficient checkpointing
        random_state=42,
    )

    # ── Load and format training data ───────────────────────────────────────
    raw_dataset = load_training_data(data_cfg["training_file"])
    dataset = raw_dataset.map(
        lambda ex: format_chat_example(ex, tokenizer, system_prompt),
        remove_columns=raw_dataset.column_names,
    )

    val_split = data_cfg.get("validation_split", 0.0)
    if val_split > 0:
        split = dataset.train_test_split(test_size=val_split, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        print(f"Train: {len(train_dataset)} | Eval: {len(eval_dataset)}")
    else:
        train_dataset = dataset
        eval_dataset = None

    # ── Training arguments ──────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 100),
        eval_steps=train_cfg.get("eval_steps", 100) if eval_dataset else None,
        evaluation_strategy="steps" if eval_dataset else "no",
        save_total_limit=2,
        load_best_model_at_end=bool(eval_dataset),
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    )

    # ── Train ────────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=model_cfg["max_seq_length"],
        dataset_num_proc=2,
        args=training_args,
    )

    print("Starting training...")
    trainer_stats = trainer.train()
    print(f"Training complete. Loss: {trainer_stats.training_loss:.4f}")

    # ── Save LoRA adapters + merged model ────────────────────────────────────
    adapters_dir = output_dir / "lora_adapters"
    print(f"Saving LoRA adapters to {adapters_dir}")
    model.save_pretrained(str(adapters_dir))
    tokenizer.save_pretrained(str(adapters_dir))

    # Merge LoRA weights into the base model and save full model
    merged_dir = output_dir / "merged"
    print(f"Merging and saving full model to {merged_dir}")
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    print(f"\nDone! Fine-tuned model saved to: {output_dir}")
    print("Next step: python api/main.py  (or uvicorn api.main:app --port 8000)")


if __name__ == "__main__":
    main()

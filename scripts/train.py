#!/usr/bin/env python3
"""QLoRA fine-tune TinyLlama Chat into tiny-genz (RTX 4060 8GB)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tiny-genz with QLoRA")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional override for smoke tests")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_file = ROOT / cfg["train_file"]
    eval_file = ROOT / cfg["eval_file"]
    output_dir = ROOT / cfg["output_dir"]

    if not train_file.exists():
        raise SystemExit(f"Missing {train_file}. Run prepare_data.py first.")

    print(f"Loading tokenizer/model: {cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = getattr(torch, cfg.get("bnb_4bit_compute_dtype", "float16"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        # Transformers 5 hub kernels need Triton (not on Windows)
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg["target_modules"]),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    data_files = {"train": str(train_file)}
    has_eval = eval_file.exists() and eval_file.stat().st_size > 0
    if has_eval:
        data_files["eval"] = str(eval_file)
    ds = load_dataset("json", data_files=data_files)

    def map_text(batch):
        return {
            "text": [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                for m in batch["messages"]
            ]
        }

    keep = {"text"}
    ds = ds.map(
        map_text,
        batched=True,
        remove_columns=[c for c in ds["train"].column_names if c not in keep],
    )

    # Estimate steps for warmup (TRL SFTConfig uses warmup_steps, not warmup_ratio)
    n_train = len(ds["train"])
    batch = int(cfg["per_device_train_batch_size"])
    accum = int(cfg["gradient_accumulation_steps"])
    epochs = float(cfg["num_train_epochs"])
    steps_per_epoch = max(1, n_train // max(1, batch * accum))
    total_steps = int(steps_per_epoch * epochs)
    if args.max_steps is not None:
        total_steps = args.max_steps
    warmup_steps = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.03))))

    sft_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=warmup_steps,
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 200)),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        seed=int(cfg.get("seed", 42)),
        fp16=bool(cfg.get("fp16", True)),
        optim=cfg.get("optim", "paged_adamw_8bit"),
        report_to=cfg.get("report_to", "none"),
        activation_checkpointing=True,
        max_grad_norm=0.3,
        dataset_text_field="text",
        max_length=int(cfg["max_seq_length"]),
        packing=False,
    )
    # Skip mid-train eval by default — full eval is slow on 8GB laptops
    sft_kwargs["eval_strategy"] = "no"
    if args.max_steps is not None:
        sft_kwargs["max_steps"] = args.max_steps

    training_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved tiny-genz adapters to {output_dir}")


if __name__ == "__main__":
    main()

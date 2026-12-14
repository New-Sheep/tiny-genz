#!/usr/bin/env python3
"""Interactive chat with tiny-genz LoRA adapters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextStreamer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_genz.format import SYSTEM_PROMPT


def load_model(base_model: str, adapter_dir: Path, load_in_4bit: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = None
    if load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        use_kernels=False,
    )
    has_adapter = adapter_dir.exists() and (
        (adapter_dir / "adapter_config.json").exists()
        or any(adapter_dir.glob("adapter_*.safetensors"))
        or any(adapter_dir.glob("adapter_model.bin"))
    )
    if has_adapter:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        print(f"Loaded adapters from {adapter_dir}")
    else:
        print(f"WARN: no adapters in {adapter_dir}; chatting with base model only")

    model.eval()
    return model, tokenizer


def generate_reply(model, tokenizer, messages: list[dict], *, max_new_tokens: int = 160) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    # Clear inherited max_length so it doesn't fight max_new_tokens
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.85,
            top_p=0.92,
            repetition_penalty=1.12,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )
    new_tokens = out[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with tiny-genz")
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "outputs" / "tiny-genz")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--prompt", type=str, default=None, help="Single-shot prompt then exit")
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_model(
        args.base_model,
        args.adapter_dir,
        load_in_4bit=not args.no_4bit,
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        print("tiny-genz:", end=" ", flush=True)
        reply = generate_reply(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
        if not reply:
            print()
        return

    print("tiny-genz chat — type quit/exit to leave")
    print(f"system: {SYSTEM_PROMPT[:80]}...")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit", "q"}:
            break
        messages.append({"role": "user", "content": user})
        print("tiny-genz> ", end="", flush=True)
        reply = generate_reply(model, tokenizer, messages, max_new_tokens=args.max_new_tokens)
        messages.append({"role": "assistant", "content": reply})
        # Keep context bounded
        if len(messages) > 13:
            messages = [messages[0]] + messages[-12:]


if __name__ == "__main__":
    main()

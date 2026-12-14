#!/usr/bin/env python3
"""Merge LoRA adapters and export a GGUF + Ollama Modelfile for tiny-genz."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_genz.format import SYSTEM_PROMPT

DEFAULT_TEMPLATE = """{{- if .System }}<|system|>
{{ .System }}</s>
{{- end }}{{- if .Prompt }}<|user|>
{{ .Prompt }}</s>
{{- end }}<|assistant|>
"""


def merge_adapters(base_model: str, adapter_dir: Path, merged_dir: Path) -> None:
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )
    print(f"Loading adapters: {adapter_dir}")
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    print("Merging LoRA into base weights...")
    model = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged HF model -> {merged_dir}")
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))


def ensure_llama_cpp(tools_dir: Path) -> Path:
    """Shallow-clone llama.cpp if needed; return convert_hf_to_gguf.py path."""
    repo = tools_dir / "llama.cpp"
    convert_script = repo / "convert_hf_to_gguf.py"
    if convert_script.exists():
        return convert_script

    tools_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cloning llama.cpp into {repo} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", str(repo)],
        check=True,
    )
    if not convert_script.exists():
        raise SystemExit(f"Missing convert script: {convert_script}")
    return convert_script


def convert_gguf(convert_script: Path, merged_dir: Path, gguf_path: Path, outtype: str) -> None:
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(convert_script),
        str(merged_dir),
        "--outfile",
        str(gguf_path),
        "--outtype",
        outtype,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def write_modelfile(modelfile: Path, gguf_path: Path, system_prompt: str) -> None:
    # FROM must be absolute or relative to Modelfile location for local GGUF
    from_path = gguf_path.resolve().as_posix()
    content = f"""FROM {from_path}

SYSTEM \"\"\"{system_prompt}\"\"\"

TEMPLATE \"\"\"{DEFAULT_TEMPLATE}\"\"\"

PARAMETER temperature 0.85
PARAMETER top_p 0.92
PARAMETER repeat_penalty 1.12
PARAMETER stop "</s>"
PARAMETER stop "<|user|>"
PARAMETER stop "<|system|>"
"""
    modelfile.write_text(content, encoding="utf-8")
    print(f"Wrote {modelfile}")


def ollama_create(name: str, modelfile: Path) -> None:
    cmd = ["ollama", "create", name, "-f", str(modelfile)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export tiny-genz to Ollama")
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "outputs" / "tiny-genz")
    parser.add_argument("--merged-dir", type=Path, default=ROOT / "outputs" / "tiny-genz-merged")
    parser.add_argument("--gguf", type=Path, default=ROOT / "outputs" / "tiny-genz.q8_0.gguf")
    parser.add_argument("--outtype", default="q8_0", help="GGUF outtype: f16, q8_0, q4_0, ...")
    parser.add_argument("--model-name", default="tiny-genz")
    parser.add_argument("--modelfile", type=Path, default=ROOT / "Modelfile")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--skip-ollama", action="store_true")
    args = parser.parse_args()

    if not args.adapter_dir.exists() or not (args.adapter_dir / "adapter_config.json").exists():
        raise SystemExit(f"Missing adapters in {args.adapter_dir}")

    if not args.skip_merge:
        merge_adapters(args.base_model, args.adapter_dir, args.merged_dir)

    if not args.skip_convert:
        convert_script = ensure_llama_cpp(ROOT / "tools")
        # gguf package needed by convert script
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece"], check=True)
        convert_gguf(convert_script, args.merged_dir, args.gguf, args.outtype)

    write_modelfile(args.modelfile, args.gguf, SYSTEM_PROMPT)

    if not args.skip_ollama:
        ollama_create(args.model_name, args.modelfile)
        print(f"\nDone. Chat with: ollama run {args.model_name}")


if __name__ == "__main__":
    main()

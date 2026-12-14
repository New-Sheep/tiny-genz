# tiny-genz

[![GitHub](https://img.shields.io/badge/github-New--Sheep%2Ftiny--genz-blue)](https://github.com/New-Sheep/tiny-genz)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-tiny--genz-yellow)](https://huggingface.co/IndianJamieVardy/tiny-genz)

Fine-tune **TinyLlama 1.1B Chat** into a Gen Z–style chat model (`tiny-genz`) on a local **RTX 4060 Laptop (8GB)** using 4-bit QLoRA.

Training data comes from free Hugging Face downloads (Reddit-style chat), filtered with a slang lexicon — not from scraping social networks yourself.

## Setup

```powershell
cd C:\DarkGenus\tiny-genz
# Prefer Python 3.11 on Windows for torch/bitsandbytes
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Requires a working CUDA PyTorch install that matches your driver (RTX 4060 Laptop / 8GB).

## Pipeline

```powershell
# 1) Download free HF chat datasets
python scripts\download_data.py

# 2) Filter toward Gen Z / informal register → data\processed\*.jsonl
python scripts\prepare_data.py

# 3) QLoRA train → outputs\tiny-genz
python scripts\train.py

# 4) Chat
python scripts\chat.py
```

Smoke-test training (few steps):

```powershell
python scripts\train.py --max-steps 20
```

Single prompt:

```powershell
python scripts\chat.py --prompt "bro left me on read what do i do"
```

## Export to Ollama

Merge LoRA → GGUF → register as `tiny-genz`:

```powershell
python scripts\export_ollama.py
ollama run tiny-genz
```

## Layout

| Path | Role |
|------|------|
| `configs/train.yaml` | QLoRA / training hyperparams |
| `src/tiny_genz/` | lexicon, filter, chat formatting |
| `scripts/` | download → prepare → train → chat |
| `data/raw/` | downloaded HF JSONL |
| `data/processed/` | filtered `train.jsonl` / `eval.jsonl` |
| `outputs/tiny-genz/` | LoRA adapters + tokenizer |

## Data sources

- [Oatis123/reddit-slop-dataset-v2](https://huggingface.co/datasets/Oatis123/reddit-slop-dataset-v2) — primary Reddit banter
- [asdf98/real-human-conversations](https://huggingface.co/datasets/asdf98/real-human-conversations) — volume booster (filtered hard)

## Notes

- Base model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Stack: `transformers` + `peft` + `trl` + `bitsandbytes` (Windows-friendly)
- Lexicon seeded from `genz_gen.py` word lists for **filtering only** — template lines are not used as training text
- First full run on this machine: ~5.5k chats, 2 epochs, ~2.25h on RTX 4060 Laptop (8GB), final `train_loss ≈ 1.50`
- Style skews toward short Reddit banter (source data). For thicker Gen Z slang, raise filter volume / add more slang-heavy HF sets and retrain

## Hardware verified

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8GB)
- Training: 4-bit NF4 QLoRA, LoRA r=16

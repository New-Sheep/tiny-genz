#!/usr/bin/env python3
"""Download free Hugging Face chat datasets into data/raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw"


def _save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_reddit_slop(out_dir: Path) -> Path:
    from datasets import load_dataset

    print("Downloading Oatis123/reddit-slop-dataset-v2 ...")
    ds = load_dataset("Oatis123/reddit-slop-dataset-v2", split="train")
    rows = [dict(x) for x in ds]
    out = out_dir / "reddit_slop_v2.jsonl"
    _save_jsonl(out, rows)
    print(f"  wrote {len(rows)} rows -> {out}")
    return out


def download_real_human(
    out_dir: Path,
    *,
    max_rows: int = 80_000,
    seed: int = 42,
) -> Path:
    """Sample Reddit-ish rows from asdf98/real-human-conversations if available."""
    from datasets import load_dataset

    print("Downloading asdf98/real-human-conversations (streaming sample) ...")
    out = out_dir / "real_human_sample.jsonl"
    rows: list[dict] = []

    try:
        ds = load_dataset(
            "asdf98/real-human-conversations",
            split="train",
            streaming=True,
        )
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
        for i, row in enumerate(ds):
            if i >= max_rows:
                break
            # Prefer rows that already look like chat messages
            if "messages" in row or "conversations" in row or "messages_json" in row:
                item = dict(row)
                if "messages_json" in item and "messages" not in item:
                    try:
                        parsed = item["messages_json"]
                        if isinstance(parsed, str):
                            parsed = json.loads(parsed)
                        item["messages"] = parsed
                    except Exception:
                        pass
                rows.append(item)
            if (i + 1) % 5000 == 0:
                print(f"  scanned {i + 1}, kept {len(rows)} ...")
    except Exception as e:
        print(f"  WARN: real-human-conversations unavailable or failed: {e}")
        print("  continuing with reddit-slop only")
        _save_jsonl(out, [])
        return out

    _save_jsonl(out, rows)
    print(f"  wrote {len(rows)} rows -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download tiny-genz training datasets")
    parser.add_argument("--out-dir", type=Path, default=RAW)
    parser.add_argument("--max-real-human", type=int, default=80_000)
    parser.add_argument("--skip-real-human", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    download_reddit_slop(args.out_dir)
    if not args.skip_real_human:
        download_real_human(args.out_dir, max_rows=args.max_real_human)
    print("Done.")


if __name__ == "__main__":
    main()

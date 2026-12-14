#!/usr/bin/env python3
"""Filter downloaded chats and write train/eval JSONL for SFT."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_genz.filter import extract_messages, is_good_conversation
from tiny_genz.format import to_train_row

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def prepare(
    raw_paths: list[Path],
    *,
    min_slang: float,
    eval_ratio: float,
    seed: int,
    out_dir: Path,
) -> None:
    rng = random.Random(seed)
    kept: list[dict] = []
    stats = {"seen": 0, "kept": 0, "reasons": {}}

    for path in raw_paths:
        rows = load_jsonl(path)
        print(f"Scanning {path.name}: {len(rows)} rows")
        for row in rows:
            stats["seen"] += 1
            msgs = extract_messages(row)
            if not msgs:
                stats["reasons"]["no_messages"] = stats["reasons"].get("no_messages", 0) + 1
                continue
            ok, score, reason = is_good_conversation(msgs, min_slang_score=min_slang)
            if not ok:
                stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                continue
            train_row = to_train_row(msgs)
            if train_row is None:
                stats["reasons"]["bad_format"] = stats["reasons"].get("bad_format", 0) + 1
                continue
            train_row["_slang_score"] = round(score, 3)
            train_row["_source"] = path.name
            kept.append(train_row)
            stats["kept"] += 1

    # Deduplicate by assistant+user fingerprint
    deduped: list[dict] = []
    seen_fp: set[str] = set()
    for row in kept:
        body = json.dumps(row["messages"][1:], ensure_ascii=False)
        fp = body.lower()[:500]
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        deduped.append(row)

    rng.shuffle(deduped)
    n_eval = max(1, int(len(deduped) * eval_ratio)) if deduped else 0
    eval_rows = deduped[:n_eval]
    train_rows = deduped[n_eval:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"

    def write(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                clean = {"messages": r["messages"]}
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    write(train_path, train_rows)
    write(eval_path, eval_rows)

    print("---")
    print(f"seen={stats['seen']} kept_pre_dedup={stats['kept']} deduped={len(deduped)}")
    print(f"train={len(train_rows)} -> {train_path}")
    print(f"eval={len(eval_rows)} -> {eval_path}")
    print("reject reasons:", json.dumps(stats["reasons"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare filtered tiny-genz JSONL")
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    parser.add_argument("--min-slang", type=float, default=1.5)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    candidates = [
        args.raw_dir / "reddit_slop_v2.jsonl",
        args.raw_dir / "real_human_sample.jsonl",
    ]
    raw_paths = [p for p in candidates if p.exists() and p.stat().st_size > 0]
    if not raw_paths:
        raise SystemExit(f"No raw JSONL found under {args.raw_dir}. Run download_data.py first.")

    prepare(
        raw_paths,
        min_slang=args.min_slang,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()

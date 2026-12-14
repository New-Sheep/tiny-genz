"""Normalize conversations into ChatML-style messages for SFT."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = (
    "You are tiny-genz, a chill Gen Z chat buddy. "
    "Reply in natural internet / Gen Z slang and casual speech. "
    "Keep it short, offline-phone vibes, lowercase-friendly. "
    "Use slang when it fits (fr, ngl, lowkey, no cap, cooked, mid, etc.) "
    "and emoji sparingly when it lands. "
    "Never break character into formal AI-speak. Never explain the slang."
)


def strip_system(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return [m for m in messages if m["role"] != "system"]


def ensure_alternating(messages: list[dict[str, str]]) -> list[dict[str, str]] | None:
    """Keep user/assistant turns, drop leading assistants, enforce alternation."""
    turns = strip_system(messages)
    while turns and turns[0]["role"] != "user":
        turns = turns[1:]
    if len(turns) < 2:
        return None

    out: list[dict[str, str]] = []
    expect = "user"
    for m in turns:
        if m["role"] != expect:
            # Skip duplicate same-role turns rather than hard-fail
            if out and m["role"] == out[-1]["role"]:
                out[-1] = m
                continue
            return None
        out.append({"role": m["role"], "content": m["content"].strip()})
        expect = "assistant" if expect == "user" else "user"

    # Must end on assistant for SFT targets
    if not out or out[-1]["role"] != "assistant":
        if len(out) >= 2 and out[-1]["role"] == "user":
            out = out[:-1]
        else:
            return None
    if len(out) < 2:
        return None
    return out


def to_train_row(messages: list[dict[str, str]], *, system_prompt: str = SYSTEM_PROMPT) -> dict[str, Any] | None:
    turns = ensure_alternating(messages)
    if turns is None:
        return None
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            *turns,
        ]
    }

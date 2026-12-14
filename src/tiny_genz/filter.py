"""Score and filter conversations toward Gen Z / informal chat register."""

from __future__ import annotations

import re
from typing import Any

from tiny_genz.lexicon import BOT_BOILERPLATE, EMOJI_MARKERS, SLANG_PHRASES

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
MARKDOWN_WALL_RE = re.compile(r"(^|\n)\s{0,3}(#{1,6}\s|[-*+]\s|\d+\.\s|>\s)", re.MULTILINE)
WHITESPACE_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return WHITESPACE_RE.sub(" ", (text or "").strip().lower())


def extract_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """Pull a messages list from common HF chat dataset shapes."""
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
    elif isinstance(row.get("conversations"), list):
        msgs = []
        for turn in row["conversations"]:
            role = turn.get("role") or turn.get("from") or ""
            content = turn.get("content") or turn.get("value") or ""
            role_l = str(role).lower()
            if role_l in ("human", "user"):
                role_l = "user"
            elif role_l in ("gpt", "assistant", "bot"):
                role_l = "assistant"
            elif role_l == "system":
                role_l = "system"
            else:
                continue
            msgs.append({"role": role_l, "content": str(content)})
    else:
        return None

    cleaned: list[dict[str, str]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).lower()
        content = str(m.get("content", "")).strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned or None


def assistant_texts(messages: list[dict[str, str]]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "assistant"]


def all_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages)


def has_bot_boilerplate(text: str) -> bool:
    low = text.lower()
    return any(b in low for b in BOT_BOILERPLATE)


def slang_score(text: str) -> float:
    """Heuristic score: slang phrase hits + emoji + informal casing cues."""
    low = _norm(text)
    if not low:
        return 0.0

    hits = 0.0
    for phrase in SLANG_PHRASES:
        if phrase in low:
            hits += 1.0 if " " in phrase else 0.6

    emoji_hits = sum(1 for e in EMOJI_MARKERS if e in text)
    hits += emoji_hits * 0.8

    # Lowercase-heavy short chat vibes
    letters = [c for c in text if c.isalpha()]
    if letters:
        lower_ratio = sum(1 for c in letters if c.islower()) / len(letters)
        if lower_ratio > 0.85 and len(text) < 280:
            hits += 0.5

    # Contractions / chat particles
    for tok in (" n ", " im ", " i'm ", " u ", " ur ", " rn ", " tbh ", " ngl "):
        if tok in f" {low} ":
            hits += 0.4

    return hits


def length_ok(messages: list[dict[str, str]], *, min_chars: int = 10, max_chars: int = 350) -> bool:
    assistants = assistant_texts(messages)
    if not assistants:
        return False
    for a in assistants:
        n = len(a.strip())
        if n < min_chars or n > max_chars:
            return False
    users = [m["content"] for m in messages if m["role"] == "user"]
    for u in users:
        if len(u.strip()) > 600:
            return False
    return True


def turn_count_ok(messages: list[dict[str, str]], *, min_turns: int = 2, max_turns: int = 12) -> bool:
    non_system = [m for m in messages if m["role"] != "system"]
    return min_turns <= len(non_system) <= max_turns


def is_good_conversation(
    messages: list[dict[str, str]],
    *,
    min_slang_score: float = 1.5,
) -> tuple[bool, float, str]:
    """Return (keep, score, reason)."""
    text = all_text(messages)
    if has_bot_boilerplate(text):
        return False, 0.0, "boilerplate"
    if URL_RE.search(text):
        return False, 0.0, "url"
    if MARKDOWN_WALL_RE.search(text) and text.count("\n") > 6:
        return False, 0.0, "markdown_wall"
    if not turn_count_ok(messages):
        return False, 0.0, "turn_count"
    if not length_ok(messages):
        return False, 0.0, "length"

    # Score primarily on assistant side (style we want to learn)
    a_text = "\n".join(assistant_texts(messages))
    score = slang_score(a_text)
    # Mild boost from user side informal cues
    u_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
    score += 0.25 * slang_score(u_text)

    if score < min_slang_score:
        return False, score, "low_slang"
    return True, score, "ok"

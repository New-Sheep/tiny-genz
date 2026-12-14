"""Gen Z slang lexicon — seeded from genz_gen.py plus common internet slang.

Used only for filtering / scoring downloaded chat data, not as training text.
"""

from __future__ import annotations

OPENERS = [
    "low-key",
    "ngl",
    "not gonna lie",
    "deadass",
    "fr",
    "ok so",
    "bruh",
    "nah cuz",
    "lowkey",
    "idk why but",
]

SUBJECTS = [
    "unc",
    "bro",
    "my unc",
    "that man",
    "them boys",
    "my guy",
    "the opps",
    "my mans",
    "shorty",
    "the whole gc",
]

VERBS = [
    "pulled up",
    "jumped",
    "aired me",
    "dipped",
    "went crazy",
    "folded",
    "lost his shit",
    "fumbled it",
    "hit my line",
    "left me on read",
    "got cooked",
    "started yappin",
    "took the l",
    "flopped",
    "said nun",
    "switched up",
    "ran it down",
]

TAILS = [
    "type shit",
    "n i lost my shit",
    "n im dead",
    "n thats on me",
    "fr fr",
    "no cap",
    "idk man",
    "n thats diabolical",
    "like be fr",
    "we move",
    "it is what it is",
    "n i aint even trippin",
    "sheesh",
]

ADJ = [
    "diabolical",
    "mad",
    "wild",
    "crazy",
    "insane",
    "nasty",
    "tuff",
    "mid",
    "lowkey tragic",
]

# Extra single tokens / short phrases common in Gen Z / internet chat
EXTRA_SLANG = [
    "no cap",
    "cap",
    "rizz",
    "mid",
    "cooked",
    "goated",
    "bussin",
    "sus",
    "bet",
    "slay",
    "periodt",
    "lowkey",
    "highkey",
    "deadass",
    "ong",
    "fr fr",
    "be fr",
    "on god",
    "finna",
    "ion",
    "aint",
    "ain't",
    "imo",
    "tbh",
    "imo",
    "idk",
    "idc",
    "lmao",
    "lmfao",
    "wtf",
    "omg",
    "yall",
    "y'all",
    "gonna",
    "wanna",
    "gotta",
    "kinda",
    "sorta",
    "af",
    "asf",
    "im dead",
    "i'm dead",
    "im crying",
    "i'm crying",
    "not me",
    "the way",
    "its giving",
    "it's giving",
    "main character",
    "down bad",
    "down horrendous",
    "ate that",
    "ate",
    "left on read",
    "hit my line",
    "the opps",
    "gc",
    "ratio",
    "cope",
    "seethe",
    "skill issue",
    "touch grass",
    "npc",
    "sigma",
    "based",
    "cringe",
    "valid",
    "say less",
    "i fear",
    "bestie",
    "girl",
    "dude",
    "bruh",
    "bro",
    "fam",
    "lit",
    "fire",
    "trash",
    "w",
    "l",
    "took an l",
    "took the l",
    "big w",
    "big l",
]

EMOJI_MARKERS = ["😭", "💀", "🙏", "🔥", "😂", "🤣", "😩", "👀", "✨", "💅", "🤡", "💯"]

# Phrases that often indicate bot / forum / essay junk
BOT_BOILERPLATE = [
    "[deleted]",
    "[removed]",
    "tl;dr",
    "tldr",
    "edit:",
    "edited:",
    "i am a bot",
    "i'm a bot",
    "this action was performed",
    "automoderator",
    "moderator",
    "as an ai",
    "as a language model",
]


def all_slang_phrases() -> list[str]:
    """Flatten lexicon into lowercase phrases for scoring."""
    parts: list[str] = []
    for group in (OPENERS, SUBJECTS, VERBS, TAILS, ADJ, EXTRA_SLANG):
        parts.extend(group)
    # Dedup while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        key = p.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


SLANG_PHRASES = all_slang_phrases()

from __future__ import annotations

import re

# Regex post-filter for LLM-generated conversational text (BUILD_SPEC.md §8.4/§8.5).
# Pulled forward from Phase 6: once the LLM drives more of the conversation (natural
# multi-field chat rather than one fixed templated question at a time), it has real
# surface area to violate the non-negotiable rules — this is a best-effort net, not a
# guarantee, and Phase 6 should build on it rather than assume it's complete.
#
# Deliberately does NOT ban the word "age" itself — asking for it is required data
# collection ("What is your age?"), not commentary. It bans commentary-shaped framing
# around it ("too old", "at your age") plus decision/outcome speculation and any
# mention of gender (never a collected field, so there's no legitimate reason for it
# to appear at all).
_BANNED_PATTERNS = [
    r"\bapprov\w*\b",
    r"\bdeclin\w*\b",
    r"\breject\w*\b",
    r"\blikely\b",
    r"\bunlikely\b",
    r"\bchances?\b",
    r"\bodds\b",
    r"\bprobabilit(y|ies)\b",
    r"\bqualif\w*\b",
    r"\bcredit\s*score\b",
    r"\bgender\b",
    r"\bmale\b",
    r"\bfemale\b",
    r"\btoo\s+(old|young)\b",
    r"\bat\s+your\s+age\b",
]

_BANNED_RE = re.compile("|".join(_BANNED_PATTERNS), re.IGNORECASE)


def is_safe_generated_text(text: str) -> bool:
    """True if text contains none of the banned patterns. Callers must fall back to
    fixed template copy when this returns False — never show the flagged text."""
    return _BANNED_RE.search(text) is None

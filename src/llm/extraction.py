from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz, process

from llm.client import EXTRACTION_PARAMS, OllamaError, generate

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "qwen2.5:7b-instruct-q4_K_M"

_EXTRACTION_PROMPT = Template((PROMPTS_DIR / "extraction_v1.txt").read_text())
_MULTI_EXTRACTION_PROMPT = Template((PROMPTS_DIR / "extraction_multi_v2.txt").read_text())

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


class ExtractionSchema(BaseModel):
    value: Any = None
    needs_clarification: bool = False


class MultiExtractionSchema(BaseModel):
    values: dict[str, Any] = {}


@dataclass
class ExtractionOutcome:
    value: Any | None
    needs_clarification: bool
    llm_called: bool


def parse_numeric_words(text: str) -> float | None:
    """Deterministic numeral parsing: digits anywhere in the text, or English number
    words up to ninety-nine. Returns None if nothing numeric is found — the caller
    decides whether to fall back to the LLM.

    Indian numeral forms (lakh/crore, "25k") are Phase 5 scope (BUILD_SPEC.md §5.5),
    not handled here.
    """
    text = text.strip().lower()
    if not text:
        return None

    digit_match = re.search(r"-?\d+(\.\d+)?", text)
    if digit_match:
        return float(digit_match.group())

    words = re.findall(r"[a-z]+", text)
    total = 0
    found = False
    i = 0
    while i < len(words):
        word = words[i]
        if word in _TENS:
            total += _TENS[word]
            found = True
            if i + 1 < len(words) and words[i + 1] in _ONES and _ONES[words[i + 1]] < 10:
                total += _ONES[words[i + 1]]
                i += 1
        elif word in _ONES:
            total += _ONES[word]
            found = True
        i += 1

    return float(total) if found else None


def extract_via_llm(
    field_description: str,
    raw_text: str,
    *,
    model: str = DEFAULT_MODEL,
) -> ExtractionOutcome:
    """Ask the LLM to extract a value from raw_text. Never raises — an unreachable
    Ollama or malformed model output both fall back to needs_clarification=True
    rather than crashing the flow (Phase 4 acceptance criterion)."""
    prompt = _EXTRACTION_PROMPT.substitute(field_description=field_description, transcript=raw_text)

    try:
        raw_response = generate(prompt, model=model, params=EXTRACTION_PARAMS)
    except OllamaError:
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=True)

    try:
        parsed = ExtractionSchema.model_validate(json.loads(raw_response))
    except (json.JSONDecodeError, ValidationError):
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=True)

    return ExtractionOutcome(
        value=parsed.value,
        needs_clarification=parsed.needs_clarification,
        llm_called=True,
    )


def extract_numeric(
    raw_text: str,
    field_description: str,
    *,
    use_llm: bool = True,
    model: str = DEFAULT_MODEL,
) -> ExtractionOutcome:
    """Try the deterministic parser first — the common case never calls the LLM
    (Phase 4 acceptance criterion). Only ambiguous text ("idk") falls through to the
    LLM, and only when the field's llm_extraction flag allows it."""
    parsed = parse_numeric_words(raw_text)
    if parsed is not None:
        return ExtractionOutcome(value=parsed, needs_clarification=False, llm_called=False)

    if not use_llm:
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=False)

    return extract_via_llm(field_description, raw_text, model=model)


DEFAULT_FUZZY_MATCH_THRESHOLD = 70


def extract_categorical(
    raw_text: str,
    allowed: list[str],
    *,
    threshold: int = DEFAULT_FUZZY_MATCH_THRESHOLD,
) -> ExtractionOutcome:
    """Fuzzy-match free text against a field's allowed value list.

    Deterministic, no LLM involved — BUILD_SPEC.md §5.4 recommends this over asking
    the LLM to classify a mangled transcript, and §8.2 prefers deterministic parsing
    wherever the field type permits it: no LLM call means no attack surface.
    """
    raw_text = raw_text.strip()
    if not raw_text or not allowed:
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=False)

    match = process.extractOne(raw_text.upper(), allowed, scorer=fuzz.WRatio)
    if match is None or match[1] < threshold:
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=False)

    matched_value, _score, _index = match
    return ExtractionOutcome(value=matched_value, needs_clarification=False, llm_called=False)


def _field_prompt_line(name: str, description: str, field_type: str, allowed: list[str] | None) -> str:
    if field_type == "categorical" and allowed:
        return f"- {name}: {description} (one of: {', '.join(allowed)}, or describe it naturally)"
    if field_type in ("integer", "numeric"):
        return f"- {name}: {description} (a number)"
    return f"- {name}: {description}"


def extract_fields_via_llm(
    fields: list[tuple[str, str, str, list[str] | None]],
    raw_text: str,
    *,
    model: str = DEFAULT_MODEL,
) -> dict[str, str]:
    """Given (name, description, type, allowed) tuples for the fields still missing,
    identify which of them raw_text answers. Returns {field_name: raw_span} for
    whatever it found — this is routing/segmentation only, not final value
    resolution. Callers must still run each returned span through the same
    deterministic resolvers (extract_numeric/extract_categorical) used for the
    single-field flow before trusting it.

    Never raises: an unreachable Ollama, malformed JSON, or a response naming
    fields outside the requested list all just resolve nothing — the caller
    re-asks, same fail-safe pattern as extract_via_llm.
    """
    if not fields:
        return {}

    field_list = "\n".join(_field_prompt_line(*f) for f in fields)
    prompt = _MULTI_EXTRACTION_PROMPT.substitute(field_list=field_list, transcript=raw_text)

    try:
        raw_response = generate(prompt, model=model, params=EXTRACTION_PARAMS)
    except OllamaError:
        return {}

    try:
        parsed = MultiExtractionSchema.model_validate(json.loads(raw_response))
    except (json.JSONDecodeError, ValidationError):
        return {}

    valid_names = {f[0] for f in fields}
    return {
        name: str(value)
        for name, value in parsed.values.items()
        if name in valid_names and value is not None
    }

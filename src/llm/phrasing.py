from __future__ import annotations

from pathlib import Path
from string import Template

from llm.client import PHRASING_PARAMS, OllamaError, generate

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "qwen2.5:7b-instruct-q4_K_M"

_CLARIFICATION_PROMPT = Template((PROMPTS_DIR / "phrasing_v1.txt").read_text())

FALLBACK_CLARIFICATION = "Sorry, I didn't quite catch that — could you enter it directly?"


def clarify(field_description: str, raw_text: str, *, model: str = DEFAULT_MODEL) -> str:
    """A short, on-topic follow-up asking the user to restate raw_text.

    Template-first in spirit: this is cosmetic copy, never load-bearing for the
    decision path, so an unreachable LLM or empty response both fall back to a
    fixed string rather than surfacing an error.
    """
    prompt = _CLARIFICATION_PROMPT.substitute(field_description=field_description, transcript=raw_text)

    try:
        response = generate(prompt, model=model, params=PHRASING_PARAMS, json_mode=False)
    except OllamaError:
        return FALLBACK_CLARIFICATION

    response = response.strip()
    return response if response else FALLBACK_CLARIFICATION

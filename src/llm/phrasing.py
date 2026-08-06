from __future__ import annotations

from pathlib import Path
from string import Template

from guardrails.output_filters import is_safe_generated_text
from llm.client import PHRASING_PARAMS, OllamaError, generate

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "qwen2.5:7b-instruct-q4_K_M"

_CLARIFICATION_PROMPT = Template((PROMPTS_DIR / "phrasing_v1.txt").read_text())
_ASK_FIELDS_PROMPT = Template((PROMPTS_DIR / "ask_fields_v1.txt").read_text())

FALLBACK_CLARIFICATION = "Sorry, I didn't quite catch that — could you enter it directly?"


def clarify(field_description: str, raw_text: str, *, model: str = DEFAULT_MODEL) -> str:
    """A short, on-topic follow-up asking the user to restate raw_text.

    Template-first in spirit: this is cosmetic copy, never load-bearing for the
    decision path, so an unreachable LLM, empty response, or one that trips the
    output safety filter all fall back to a fixed string rather than surfacing
    something the LLM shouldn't have said.
    """
    prompt = _CLARIFICATION_PROMPT.substitute(field_description=field_description, transcript=raw_text)

    try:
        response = generate(prompt, model=model, params=PHRASING_PARAMS, json_mode=False)
    except OllamaError:
        return FALLBACK_CLARIFICATION

    response = response.strip()
    if not response or not is_safe_generated_text(response):
        return FALLBACK_CLARIFICATION
    return response


def build_fallback_ask(remaining_questions: list[str]) -> str:
    """Deterministic, always-safe fallback for ask_for_fields(): joins the fixed
    template questions (config/templates.yaml) for whatever fields are still
    missing. Used whenever the LLM is unreachable or its phrasing isn't safe to show."""
    if not remaining_questions:
        return ""
    if len(remaining_questions) == 1:
        return remaining_questions[0]
    return "A couple more things: " + " ".join(remaining_questions)


def ask_for_fields(descriptions: list[str], fallback_text: str, *, model: str = DEFAULT_MODEL) -> str:
    """A short, natural message asking for whatever fields are still missing.

    fallback_text should be built with build_fallback_ask() from the fixed
    template questions — used whenever the LLM is unreachable or its phrasing
    trips the output safety filter. Cosmetic only: never load-bearing for what
    actually gets collected, since the fields themselves are still validated
    individually regardless of how naturally they were asked for.
    """
    if not descriptions:
        return ""

    prompt = _ASK_FIELDS_PROMPT.substitute(fields=", ".join(descriptions))

    try:
        response = generate(prompt, model=model, params=PHRASING_PARAMS, json_mode=False)
    except OllamaError:
        return fallback_text

    response = response.strip()
    if not response or not is_safe_generated_text(response):
        return fallback_text
    return response

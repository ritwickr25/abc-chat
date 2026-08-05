from __future__ import annotations

from dataclasses import dataclass

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class OllamaError(Exception):
    """Ollama is unreachable or returned an unusable response.

    Callers on the LLM side branch must never let this crash the flow — see
    llm/extraction.py and llm/phrasing.py, both of which catch this and fall back.
    """


@dataclass
class GenerationParams:
    temperature: float
    top_p: float
    max_tokens: int
    repeat_penalty: float
    seed: int


# BUILD_SPEC.md §7 Phase 4 — parameters are set per task, not globally.
EXTRACTION_PARAMS = GenerationParams(temperature=0.0, top_p=1.0, max_tokens=48, repeat_penalty=1.0, seed=42)
PHRASING_PARAMS = GenerationParams(temperature=0.3, top_p=0.9, max_tokens=120, repeat_penalty=1.1, seed=42)


def generate(
    prompt: str,
    model: str,
    params: GenerationParams,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 30.0,
    json_mode: bool = True,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "num_predict": params.max_tokens,
            "repeat_penalty": params.repeat_penalty,
            "seed": params.seed,
        },
    }
    if json_mode:
        payload["format"] = "json"

    try:
        response = requests.post(f"{base_url.rstrip('/')}/api/generate", json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise OllamaError(f"Ollama request failed: {exc}") from exc

    data = response.json()
    return data.get("response", "")

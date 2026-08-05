from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


class ModelValidationError(Exception):
    """The model service rejected the request (4xx) — a problem with what we sent,
    not an outage. Not retried."""


class ModelServiceUnavailable(Exception):
    """The model service gave no usable response after one retry. Callers must fail
    closed on this — never guess a decision (BUILD_SPEC.md §4.4)."""


@dataclass
class ScoreResult:
    probability: float
    model_version: str


def get_score(
    base_url: str,
    session_id: str,
    features: dict[str, Any],
    timeout: float = 5.0,
) -> ScoreResult:
    url = f"{base_url.rstrip('/')}/score"
    payload = {"features": features, "session_id": session_id}
    last_error: Exception | None = None

    for _attempt in range(2):  # one retry, per BUILD_SPEC.md §4.4
        try:
            response = requests.post(url, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            continue

        if 400 <= response.status_code < 500:
            raise ModelValidationError(
                f"model service rejected request: {response.status_code} {response.text}"
            )
        if response.status_code >= 500:
            last_error = RuntimeError(f"model service error {response.status_code}")
            continue

        data = response.json()
        return ScoreResult(probability=data["probability"], model_version=data["model_version"])

    raise ModelServiceUnavailable(
        f"model service unreachable after retry: {last_error}"
    ) from last_error

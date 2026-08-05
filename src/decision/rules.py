from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class Decision:
    label: Literal["APPROVED", "DECLINED"]
    template_id: str
    model_version: str
    latency_ms: int
    # Deliberately excludes probability and threshold — per BUILD_SPEC.md §4.6 those
    # are logged separately (Phase 7) from the caller's local variables, never carried
    # on this object, so they can't accidentally flow into an LLM prompt downstream.


def load_settings(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def decide(probability: float, threshold: float, model_version: str, latency_ms: int) -> Decision:
    if probability >= threshold:
        return Decision(
            label="APPROVED",
            template_id="decision_approved",
            model_version=model_version,
            latency_ms=latency_ms,
        )
    return Decision(
        label="DECLINED",
        template_id="decision_declined",
        model_version=model_version,
        latency_ms=latency_ms,
    )

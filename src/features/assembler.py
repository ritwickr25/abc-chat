from __future__ import annotations

from typing import Any

from orchestrator.session import SessionState


def assemble_features(session: SessionState) -> dict[str, Any]:
    """Session -> model input frame.

    Placeholder pipeline for Phase 2. Phase 8 replaces this with the exact
    preprocessing pipeline artifact used at training time (BUILD_SPEC.md rule #6) —
    this function must not grow hand-rolled preprocessing logic in the meantime.
    """
    return dict(session.collected)

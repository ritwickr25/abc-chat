from __future__ import annotations

from typing import Any

from orchestrator.session import Candidate, SessionState


def propose(
    session: SessionState,
    field_name: str,
    raw_value: str | None,
    extracted_value: Any,
) -> None:
    """Stage a value for confirmation. Never touches SessionState.collected.

    attempt is fixed at 1 here — Phase 5/6 own the voice retry-count guardrail
    (BUILD_SPEC.md §8.1); Phase 3 doesn't track attempts across redos yet.
    """
    session.pending_candidate = Candidate(
        field_name=field_name,
        raw_transcript=raw_value,
        extracted_value=extracted_value,
        confidence=1.0,
        route="prefilled",
        attempt=1,
    )
    session.status = "awaiting_confirmation"


def commit(session: SessionState, value: Any) -> str:
    """The only function permitted to write SessionState.collected (BUILD_SPEC.md §8.5).

    Returns the committed field's name so callers can advance the flow.
    """
    candidate = session.pending_candidate
    if candidate is None:
        raise RuntimeError("no candidate awaiting confirmation")

    session.collected[candidate.field_name] = value
    session.pending_candidate = None
    return candidate.field_name


def discard(session: SessionState) -> None:
    """Redo: drop the pending candidate and return to collecting the same field."""
    if session.pending_candidate is None:
        raise RuntimeError("no candidate awaiting confirmation to redo")
    session.pending_candidate = None
    session.status = "collecting"

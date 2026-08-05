from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


@dataclass
class Candidate:
    """A value awaiting confirmation before it can be written to SessionState.collected.

    Not yet used in Phase 1 (no confirmation gate until Phase 3) but defined now since
    SessionState references it per the BUILD_SPEC.md §4.1 interface contract.
    """

    field_name: str
    raw_transcript: str | None
    extracted_value: Any | None
    confidence: float
    route: Literal["prefilled", "needs_review", "rejected"]
    attempt: int


@dataclass
class SessionState:
    session_id: str
    turn_index: int = 0
    collected: dict[str, Any] = field(default_factory=dict)
    pending_field: str | None = None
    pending_candidate: Candidate | None = None
    input_mode: Literal["voice", "text"] = "text"
    status: Literal[
        "collecting", "awaiting_confirmation", "scoring", "complete", "exited"
    ] = "collecting"
    exit_reason: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    guardrail_flags: list[str] = field(default_factory=list)


def new_session(session_id: str, input_mode: Literal["voice", "text"] = "text") -> SessionState:
    return SessionState(session_id=session_id, input_mode=input_mode)

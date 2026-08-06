from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from orchestrator import confirmation
from orchestrator.session import Candidate, SessionState


class InputError(Exception):
    """Raised when submitted input can't be accepted for the pending field.

    The caller should re-render the same question with this message — it never advances
    turn_index or mutates SessionState.collected.
    """


@dataclass
class FieldSpec:
    name: str
    prompt_template: str
    type: str
    validation: dict[str, Any] = field(default_factory=dict)
    on_validation_fail: str | None = None
    pii: bool = False
    voice_enabled: bool = True
    allowed: list[str] | None = None
    branches: list[dict[str, Any]] = field(default_factory=list)
    numeric_parser: bool = False
    llm_extraction: bool = False
    field_description: str | None = None
    fuzzy_match: bool = False


class StateMachine:
    """Drives the question flow defined in config/flow.yaml.

    Field order, branching, and validation rules all come from config — adding or
    reordering a field is a config-only change (Phase 1 acceptance criterion).
    """

    def __init__(self, flow_path: str | Path, templates_path: str | Path):
        flow = yaml.safe_load(Path(flow_path).read_text())
        self.fields: list[FieldSpec] = [FieldSpec(**f) for f in flow["fields"]]
        self._field_by_name = {f.name: f for f in self.fields}

        templates = yaml.safe_load(Path(templates_path).read_text())
        self.questions: dict[str, str] = templates["questions"]
        self.exits: dict[str, str] = templates["exits"]
        self.completion: dict[str, str] = templates["completion"]
        self.decisions: dict[str, str] = templates.get("decisions", {})

    def start(self, session: SessionState) -> None:
        if session.status == "collecting" and session.pending_field is None and not session.collected:
            session.pending_field = self.fields[0].name

    def field_spec(self, name: str) -> FieldSpec:
        return self._field_by_name[name]

    def current_question(self, session: SessionState) -> str | None:
        if session.pending_field is None:
            return None
        spec = self._field_by_name[session.pending_field]
        return self.questions[spec.prompt_template]

    def exit_message(self, session: SessionState) -> str:
        return self.exits[session.exit_reason]

    def completion_message(self) -> str:
        return self.completion["collected"]

    def decision_message(self, template_id: str) -> str:
        return self.decisions[template_id]

    def submit(self, session: SessionState, raw_value: str, raw_transcript: str | None = None) -> None:
        """Validate raw_value for the pending field and stage it for confirmation.

        raw_value is what gets parsed. raw_transcript, if given, is what the
        confirmation card displays as "what you entered" — they differ when raw_value
        has already been resolved by llm/extraction.py (e.g. "twenty five" -> "25");
        without it the card would confusingly echo back the resolved number instead
        of what the user actually said. Defaults to raw_value when not given.

        Never writes to session.collected — see confirm(). A validation failure that
        the field marks on_validation_fail (e.g. out-of-range age) still exits
        immediately here, before any candidate exists, matching Phase 1 behaviour.
        """
        if session.status != "collecting":
            raise RuntimeError(f"cannot submit input while status is {session.status!r}")
        if session.pending_field is None:
            raise RuntimeError("no pending field to submit")

        spec = self._field_by_name[session.pending_field]
        value = self._parse(spec, raw_value)

        violation = self._check_value(spec, value)
        if violation is not None:
            if spec.on_validation_fail:
                session.status = "exited"
                session.exit_reason = spec.on_validation_fail
                session.pending_field = None
                return
            raise InputError(violation)

        displayed_value = raw_value if raw_transcript is None else raw_transcript
        confirmation.propose(session, field_name=spec.name, raw_value=displayed_value, extracted_value=value)

    def confirm(self, session: SessionState, value: Any = None) -> None:
        """Commit the pending candidate — value if the user edited it in the
        confirmation card, otherwise the originally extracted value — and advance
        the flow. This is the only path by which a field can reach collected.

        The (possibly edited) value is re-validated here: an edit can turn a
        previously-valid answer into an invalid or out-of-policy one.
        """
        if session.status != "awaiting_confirmation" or session.pending_candidate is None:
            raise RuntimeError("no candidate awaiting confirmation")

        candidate = session.pending_candidate
        final_value = candidate.extracted_value if value is None else value
        spec = self._field_by_name[candidate.field_name]

        violation = self._check_value(spec, final_value)
        if violation is not None:
            if spec.on_validation_fail:
                confirmation.discard(session)
                session.status = "exited"
                session.exit_reason = spec.on_validation_fail
                session.pending_field = None
                return
            raise InputError(violation)

        confirmation.commit(session, final_value)
        session.turn_index += 1
        session.pending_field = self._next_field(spec, final_value)
        if session.pending_field is None:
            # All fields collected — hand off to the scoring pipeline (features ->
            # model service -> decision). "complete" is reserved for once a Decision
            # actually exists; the state machine itself never renders a decision.
            session.status = "scoring"
        else:
            session.status = "collecting"

    def redo(self, session: SessionState) -> None:
        confirmation.discard(session)

    def remaining_fields(self, session: SessionState) -> list[FieldSpec]:
        """Fields not yet in session.collected, excluding any a collected branching
        field's chosen path skips (e.g. STU skips salary once employment_type is
        known). Order-independent — used by the natural-chat flow where fields can
        arrive in any order, unlike submit()/confirm()'s single pending_field."""
        skipped: set[str] = set()
        for spec in self.fields:
            if spec.name not in session.collected:
                continue
            value = session.collected[spec.name]
            for branch in spec.branches:
                condition = branch["if"]
                if "equals" in condition and value == condition["equals"]:
                    goto = branch["goto"]
                    cur_idx = self.fields.index(spec)
                    goto_idx = next(i for i, f in enumerate(self.fields) if f.name == goto)
                    for skipped_field in self.fields[cur_idx + 1 : goto_idx]:
                        skipped.add(skipped_field.name)
        return [f for f in self.fields if f.name not in session.collected and f.name not in skipped]

    def resolve_field(
        self,
        session: SessionState,
        field_name: str,
        raw_value: str,
        raw_transcript: str | None = None,
    ) -> Candidate | None:
        """Validate raw_value for field_name — which need not be session.pending_field
        — and return a ready-to-confirm Candidate. Does not stage or write anything;
        the caller (the natural-chat orchestrator) batches candidates from possibly
        several fields extracted out of one message before showing anything.

        Returns None if the value is invalid. If the field has on_validation_fail
        set, an invalid value exits the session immediately (matching submit()'s
        behaviour) — callers must check session.status after calling this. If not,
        an invalid value is just left unresolved for this field (the caller will ask
        again) rather than raising, since one bad field in a multi-field message
        shouldn't block the others.
        """
        spec = self._field_by_name[field_name]
        try:
            value = self._parse(spec, raw_value)
        except InputError:
            return None

        violation = self._check_value(spec, value)
        if violation is not None:
            if spec.on_validation_fail:
                session.status = "exited"
                session.exit_reason = spec.on_validation_fail
            return None

        displayed = raw_value if raw_transcript is None else raw_transcript
        return Candidate(
            field_name=field_name,
            raw_transcript=displayed,
            extracted_value=value,
            confidence=1.0,
            route="prefilled",
            attempt=1,
        )

    def revalidate_many(self, session: SessionState, values: dict[str, Any]) -> None:
        """Re-validate a batch of (possibly user-edited) values before commit_many()
        writes them — mirrors confirm()'s single-field re-validation so an edit on
        the batch confirmation card can't smuggle an invalid or out-of-policy value
        past what resolve_field() already checked once.

        Raises InputError on the first soft violation (caller should keep the batch
        on screen with the error shown). A hard (on_validation_fail) violation exits
        the session immediately instead, same as elsewhere.
        """
        for field_name, value in values.items():
            spec = self._field_by_name[field_name]
            violation = self._check_value(spec, value)
            if violation is not None:
                if spec.on_validation_fail:
                    session.status = "exited"
                    session.exit_reason = spec.on_validation_fail
                    return
                raise InputError(f"{field_name}: {violation}")

    def _parse(self, spec: FieldSpec, raw: str) -> Any:
        """Type conversion only. Constraint checking (range, allowed values, pattern)
        lives in _check_value() so it can also re-run on edited confirmation values."""
        raw = raw.strip()
        if not raw:
            raise InputError("This field can't be empty.")

        if spec.type == "integer":
            try:
                return int(raw)
            except ValueError:
                raise InputError("Please enter a whole number.") from None

        if spec.type == "numeric":
            try:
                return float(raw)
            except ValueError:
                raise InputError("Please enter a number.") from None

        if spec.type == "categorical":
            return raw.upper()

        if spec.type == "string":
            return raw

        raise ValueError(f"unknown field type {spec.type!r} for field {spec.name!r}")

    def _check_value(self, spec: FieldSpec, value: Any) -> str | None:
        """Constraint checks on an already-typed value. Shared by submit() (after
        parsing raw text) and confirm() (after a possible edit), so an edit can't
        smuggle an out-of-policy value past validation."""
        if spec.type in ("integer", "numeric"):
            lo = spec.validation.get("min")
            hi = spec.validation.get("max")
            if lo is not None and value < lo:
                return f"Value must be at least {lo}."
            if hi is not None and value > hi:
                return f"Value must be at most {hi}."
        elif spec.type == "categorical":
            if spec.allowed and value not in spec.allowed:
                return f"Please choose one of: {', '.join(spec.allowed)}."
        elif spec.type == "string":
            pattern = spec.validation.get("pattern")
            if pattern and not re.fullmatch(pattern, str(value)):
                return f"That doesn't match the expected format ({pattern})."
        return None

    def _next_field(self, spec: FieldSpec, value: Any) -> str | None:
        for branch in spec.branches:
            condition = branch["if"]
            if "equals" in condition and value == condition["equals"]:
                return branch["goto"]

        idx = self.fields.index(spec)
        if idx + 1 < len(self.fields):
            return self.fields[idx + 1].name
        return None

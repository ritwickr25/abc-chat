from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from decision.client import ModelServiceUnavailable, ModelValidationError, get_score
from decision.rules import decide, load_settings
from features.assembler import assemble_features
from llm.extraction import extract_categorical, extract_fields_via_llm, extract_numeric, parse_numeric_words
from llm.phrasing import ask_for_fields, build_fallback_ask
from orchestrator import confirmation
from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@st.cache_resource
def get_state_machine() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


@st.cache_resource
def get_settings() -> dict:
    return load_settings(CONFIG_DIR / "settings.yaml")


def render_confirmation_value(spec, candidate, key):
    """Editable, correctly-typed widget for the confirmation card, pre-filled with
    the candidate's extracted value. Whatever this returns is what gets committed —
    editing it is exactly how a user overrides the extracted value."""
    if spec.type == "categorical":
        index = spec.allowed.index(candidate.extracted_value) if candidate.extracted_value in spec.allowed else 0
        return st.selectbox("Edit if needed", options=spec.allowed, index=index, key=key)
    if spec.type == "integer":
        return st.number_input("Edit if needed", value=int(candidate.extracted_value), step=1, key=key)
    if spec.type == "numeric":
        return st.number_input("Edit if needed", value=float(candidate.extracted_value), key=key)
    return st.text_input("Edit if needed", value=str(candidate.extracted_value), key=key)


def _resolve_extracted_value(spec, raw_span: str, original_message: str) -> str | None:
    """Runs one field's raw span (as routed by extract_fields_via_llm) through the
    same deterministic resolver used by that field type — numeric parser/LLM
    fallback for numbers, rapidfuzz for categoricals — exactly mirroring how a
    single typed answer would have been resolved. Fields with neither flag (e.g.
    pincode) pass through unresolved; StateMachine.resolve_field()'s own parsing
    and validation catches anything not actually valid.

    Returns None if resolution fails outright (caller should treat the field as
    still unanswered, not stage a bad candidate).
    """
    if spec.type in ("integer", "numeric") and (spec.numeric_parser or spec.llm_extraction):
        # Hallucination guard: the extraction_multi_v1 prompt says "never invent a
        # value", but a 7B quantized model doesn't always obey that on a short or
        # ambiguous message (e.g. "No" has no numeric content at all, yet the model
        # can still return a plausible-looking age). extract_numeric() on the
        # LLM-claimed span can't catch this — the span is well-formed, just
        # fabricated. Requiring the *original message* to contain some numeral
        # closes that gap without needing the exact digits to line up (a
        # multi-number message still needs the LLM's routing to say which number
        # belongs to which field).
        if parse_numeric_words(original_message) is None:
            return None

        description = spec.field_description or spec.name
        outcome = extract_numeric(raw_span, description, use_llm=spec.llm_extraction)
        if outcome.value is None or outcome.needs_clarification:
            return None
        # extract_numeric always yields a float ("twenty five" -> 25.0); an integer
        # field's strict int(raw) parse rejects "25.0", so format per field type.
        return str(int(outcome.value)) if spec.type == "integer" else str(outcome.value)

    if spec.type == "categorical" and spec.fuzzy_match:
        # No equivalent gate needed here: extract_categorical() already requires a
        # genuine fuzzy match against a small fixed vocabulary (score >= threshold),
        # which is a much narrower target for a hallucinated value to hit than "any
        # digit string" is for numeric fields.
        outcome = extract_categorical(raw_span, spec.allowed)
        if outcome.value is None or outcome.needs_clarification:
            return None
        return outcome.value

    return raw_span


def _ask_for_remaining(sm: StateMachine, remaining: list) -> str:
    """Builds both the safe fallback (fixed template questions) and the natural
    LLM-smoothed ask for a list of still-missing fields."""
    questions = [sm.questions[f.prompt_template] for f in remaining]
    descriptions = [f.field_description or f.name for f in remaining]
    fallback = build_fallback_ask(questions)
    return ask_for_fields(descriptions, fallback)


def handle_chat_message(sm: StateMachine, session, user_message: str) -> None:
    """Runs when the user sends a free-text chat message. Routes the message to
    whichever still-missing fields it answers (LLM does routing only — final values
    still go through the same deterministic parser/fuzzy-match as before), and
    stages whatever resolved as a batch confirmation card. If a hard-exit field
    (e.g. out-of-range age) turns up, the session ends immediately. If nothing
    resolved, asks again for what's still missing.
    """
    st.session_state.history.append({"role": "user", "text": user_message})

    remaining = sm.remaining_fields(session)
    if not remaining:
        return

    field_descriptors = [(f.name, f.field_description or f.name, f.type, f.allowed) for f in remaining]
    raw_extracted = extract_fields_via_llm(field_descriptors, user_message)

    candidates = []
    for field_name, raw_span in raw_extracted.items():
        spec = sm.field_spec(field_name)
        resolved = _resolve_extracted_value(spec, raw_span, user_message)
        if resolved is None:
            continue

        candidate = sm.resolve_field(session, field_name, resolved, raw_transcript=raw_span)
        if session.status == "exited":
            st.session_state.history.append({"role": "assistant", "text": sm.exit_message(session)})
            return
        if candidate is not None:
            candidates.append(candidate)

    if candidates:
        confirmation.propose_many(session, candidates)
        st.session_state.history.append(
            {"role": "assistant", "text": "Here's what I've got so far — take a look below:"}
        )
    else:
        st.session_state.history.append({"role": "assistant", "text": _ask_for_remaining(sm, remaining)})


def handle_chat_confirm(sm: StateMachine, session, edited_values: dict) -> None:
    """Runs on the batch confirmation card's Confirm click. Re-validates every
    (possibly edited) value before committing — an edit can turn a previously-valid
    answer into an invalid or out-of-policy one, same reasoning as the single-field
    flow's confirm()."""
    sm.revalidate_many(session, edited_values)
    if session.status == "exited":
        st.session_state.history.append({"role": "assistant", "text": sm.exit_message(session)})
        return

    confirmation.commit_many(session, edited_values)
    session.turn_index += 1

    remaining = sm.remaining_fields(session)
    if remaining:
        session.status = "collecting"
        st.session_state.history.append({"role": "assistant", "text": _ask_for_remaining(sm, remaining)})
    else:
        session.status = "scoring"


def handle_chat_redo(sm: StateMachine, session) -> None:
    confirmation.discard_many(session)
    session.turn_index += 1  # fresh widget keys for whatever gets extracted next


def render_history() -> None:
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.write(turn["text"])


def main() -> None:
    st.set_page_config(page_title="ABC Credit — Loan Application")
    st.title("ABC Credit — Loan Application")

    sm = get_state_machine()

    if "session" not in st.session_state:
        st.session_state.session = new_session(session_id=str(uuid.uuid4()))
    if "error" not in st.session_state:
        st.session_state.error = None
    if "history" not in st.session_state:
        st.session_state.history = []
        greeting = _ask_for_remaining(sm, sm.remaining_fields(st.session_state.session))
        st.session_state.history.append({"role": "assistant", "text": greeting})

    session = st.session_state.session
    render_history()

    if session.status == "collecting":
        user_message = st.chat_input("Type your message…")
        if user_message:
            handle_chat_message(sm, session, user_message)
            st.rerun()

    elif session.status == "awaiting_confirmation":
        with st.chat_message("assistant"):
            st.write("Here's what I've got — please check it over:")

        edited_values = {}
        for candidate in session.pending_candidates:
            spec = sm.field_spec(candidate.field_name)
            label = sm.questions.get(spec.prompt_template, spec.name)
            st.caption(f"{label} — you said: “{candidate.raw_transcript}”")
            key = f"confirm_{candidate.field_name}_{session.turn_index}"
            edited_values[candidate.field_name] = render_confirmation_value(spec, candidate, key)

        if st.session_state.error:
            st.error(st.session_state.error)

        confirm_col, redo_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm", key=f"confirm_batch_{session.turn_index}"):
                try:
                    handle_chat_confirm(sm, session, edited_values)
                    st.session_state.error = None
                except InputError as exc:
                    st.session_state.error = str(exc)
                st.rerun()
        with redo_col:
            if st.button("Redo", key=f"redo_batch_{session.turn_index}"):
                handle_chat_redo(sm, session)
                st.session_state.error = None
                st.rerun()

    elif session.status == "exited":
        with st.chat_message("assistant"):
            st.warning(sm.exit_message(session))
        st.caption(f"Exit reason: {session.exit_reason}")

    elif session.status == "scoring":
        settings = get_settings()
        model_cfg = settings["model_service"]
        with st.spinner("Scoring your application…"):
            features = assemble_features(session)
            start = time.perf_counter()
            try:
                result = get_score(
                    model_cfg["base_url"],
                    session.session_id,
                    features,
                    timeout=model_cfg.get("timeout_seconds", 5),
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                st.session_state.decision = decide(
                    probability=result.probability,
                    threshold=settings["decision"]["threshold"],
                    model_version=result.model_version,
                    latency_ms=latency_ms,
                )
                session.status = "complete"
            except (ModelValidationError, ModelServiceUnavailable):
                # Fail closed — never guess a decision (BUILD_SPEC.md §4.4).
                session.status = "exited"
                session.exit_reason = "model_unavailable"
        st.rerun()

    elif session.status == "complete":
        decision = st.session_state.decision
        message = sm.decision_message(decision.template_id)
        with st.chat_message("assistant"):
            if decision.label == "APPROVED":
                st.success(message)
            else:
                st.info(message)
        st.caption(f"Decision: {decision.label}")
        st.json(session.collected)
        print(session.collected, flush=True)  # noqa: T201 -- Phase 1 acceptance criterion


if __name__ == "__main__":
    main()

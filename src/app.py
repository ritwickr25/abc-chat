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
from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@st.cache_resource
def get_state_machine() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


@st.cache_resource
def get_settings() -> dict:
    return load_settings(CONFIG_DIR / "settings.yaml")


def render_input(spec, key: str) -> str:
    """Render the widget for a field and return its value as a string.

    Phase 1 is text-only: number/string fields are text inputs, categorical fields are
    dropdowns. Everything is normalized to a string here — StateMachine._parse() owns
    type conversion so voice-sourced values (Phase 5) go through the identical path.
    """
    if spec.type == "categorical":
        choice = st.selectbox("Your answer", options=spec.allowed, key=key)
        return choice
    return st.text_input("Your answer", key=key)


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


def main() -> None:
    st.set_page_config(page_title="ABC Credit — Loan Application")
    st.title("ABC Credit — Loan Application")

    sm = get_state_machine()

    if "session" not in st.session_state:
        st.session_state.session = new_session(session_id=str(uuid.uuid4()))
        sm.start(st.session_state.session)
    if "error" not in st.session_state:
        st.session_state.error = None

    session = st.session_state.session

    if session.status == "collecting":
        spec = sm.field_spec(session.pending_field)
        st.write(sm.current_question(session))

        if st.session_state.error:
            st.error(st.session_state.error)

        widget_key = f"input_{session.turn_index}_{spec.name}"
        raw_value = render_input(spec, widget_key)

        if st.button("Submit", key=f"submit_{session.turn_index}"):
            try:
                sm.submit(session, raw_value)
                st.session_state.error = None
            except InputError as exc:
                st.session_state.error = str(exc)
            st.rerun()

    elif session.status == "awaiting_confirmation":
        candidate = session.pending_candidate
        spec = sm.field_spec(candidate.field_name)

        st.write(sm.current_question(session))
        st.caption(f"You entered: {candidate.raw_transcript}")

        if st.session_state.error:
            st.error(st.session_state.error)

        edit_key = f"confirm_{session.turn_index}_{candidate.field_name}"
        edited_value = render_confirmation_value(spec, candidate, edit_key)

        confirm_col, redo_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm", key=f"confirm_btn_{session.turn_index}"):
                try:
                    sm.confirm(session, edited_value)
                    st.session_state.error = None
                except InputError as exc:
                    st.session_state.error = str(exc)
                st.rerun()
        with redo_col:
            if st.button("Redo", key=f"redo_btn_{session.turn_index}"):
                sm.redo(session)
                st.session_state.error = None
                st.rerun()

    elif session.status == "exited":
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
        if decision.label == "APPROVED":
            st.success(message)
        else:
            st.info(message)
        st.caption(f"Decision: {decision.label}")
        st.json(session.collected)
        print(session.collected, flush=True)  # noqa: T201 -- Phase 1 acceptance criterion


if __name__ == "__main__":
    main()

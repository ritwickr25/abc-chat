from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@st.cache_resource
def get_state_machine() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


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

    elif session.status == "exited":
        st.warning(sm.exit_message(session))
        st.caption(f"Exit reason: {session.exit_reason}")

    elif session.status == "complete":
        st.success(sm.completion_message())
        st.json(session.collected)
        print(session.collected, flush=True)  # noqa: T201 -- Phase 1 acceptance criterion


if __name__ == "__main__":
    main()

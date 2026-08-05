from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import app
from llm.client import DEFAULT_BASE_URL, OllamaError
from llm.extraction import ExtractionOutcome, extract_numeric, extract_via_llm, parse_numeric_words
from orchestrator.session import new_session
from orchestrator.state_machine import StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@pytest.fixture
def sm() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


# --- Deterministic parser: the required transforms, no LLM involved -----------------


@pytest.mark.parametrize(
    "raw_text",
    ["twenty five", "25 yrs", "I'm 25"],
)
def test_required_phrasings_extract_to_25_without_llm(raw_text: str):
    outcome = extract_numeric(raw_text, "age in years", use_llm=False)
    assert outcome.value == 25
    assert outcome.needs_clarification is False
    assert outcome.llm_called is False


def test_idk_sets_needs_clarification_without_calling_llm():
    outcome = extract_numeric("idk", "age in years", use_llm=False)
    assert outcome.value is None
    assert outcome.needs_clarification is True
    assert outcome.llm_called is False


def test_numeric_parser_success_never_calls_the_llm(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM must not be called when the deterministic parser succeeds")

    monkeypatch.setattr("llm.extraction.generate", fail_if_called)

    outcome = extract_numeric("twenty five", "age in years", use_llm=True)

    assert outcome.value == 25
    assert outcome.llm_called is False


def test_parse_numeric_words_returns_none_for_non_numeric_text():
    assert parse_numeric_words("why do you need this") is None
    assert parse_numeric_words("") is None


# --- LLM fallback: malformed/unreachable never crashes -------------------------------


def test_ambiguous_reply_with_llm_enabled_falls_back_to_llm(monkeypatch):
    called = {}

    def fake_generate(prompt, model, params, **kwargs):
        called["invoked"] = True
        assert "idk" in prompt  # transcript is delimited into the prompt, not lost
        return '{"value": null, "needs_clarification": true}'

    monkeypatch.setattr("llm.extraction.generate", fake_generate)

    outcome = extract_numeric("idk", "monthly net salary in rupees", use_llm=True)

    assert called.get("invoked") is True
    assert outcome.needs_clarification is True
    assert outcome.llm_called is True


def test_malformed_llm_json_never_crashes(monkeypatch):
    monkeypatch.setattr("llm.extraction.generate", lambda *a, **k: "not valid json {{{")

    outcome = extract_via_llm("age in years", "some reply")

    assert outcome.value is None
    assert outcome.needs_clarification is True
    assert outcome.llm_called is True


def test_llm_response_missing_expected_shape_never_crashes(monkeypatch):
    monkeypatch.setattr("llm.extraction.generate", lambda *a, **k: '{"unexpected": "shape"}')

    outcome = extract_via_llm("age in years", "some reply")

    # unexpected but valid JSON -> Pydantic defaults fill in safely, no crash
    assert outcome.needs_clarification is False
    assert outcome.value is None


def test_unreachable_ollama_never_crashes(monkeypatch):
    def raise_ollama_error(*args, **kwargs):
        raise OllamaError("connection refused")

    monkeypatch.setattr("llm.extraction.generate", raise_ollama_error)

    outcome = extract_via_llm("age in years", "some reply")

    assert outcome.value is None
    assert outcome.needs_clarification is True
    assert outcome.llm_called is True


# --- Two-attempt cap in app.handle_submit: no third LLM call -------------------------


class _FakeSessionState(dict):
    """Minimal stand-in for st.session_state: supports the attribute-and-item access
    pattern handle_submit() uses, without needing a running Streamlit app."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def test_two_failed_extractions_force_fallback_with_no_third_llm_call(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    sm.start(session)
    spec = sm.field_spec("var3_age")

    call_count = 0

    def fake_extract_numeric(raw_text, description, *, use_llm, model=None):
        nonlocal call_count
        call_count += 1
        return ExtractionOutcome(value=None, needs_clarification=True, llm_called=use_llm)

    monkeypatch.setattr(app, "extract_numeric", fake_extract_numeric)
    monkeypatch.setattr(app, "clarify", lambda *a, **k: "please clarify")
    monkeypatch.setattr(
        app, "st", SimpleNamespace(session_state=_FakeSessionState(extraction_attempts={}, error=None))
    )

    app.handle_submit(sm, session, spec, "idk")
    assert call_count == 1
    assert app.st.session_state.extraction_attempts["var3_age"] == 1
    assert session.status == "collecting"

    app.handle_submit(sm, session, spec, "idk")
    assert call_count == 2
    assert app.st.session_state.extraction_attempts["var3_age"] == 2

    # Third attempt: extraction must not run again — raw text goes straight to
    # sm.submit(), which fails its own strict int() parse (the "deterministic
    # widget" fallback) rather than triggering a third LLM call.
    app.handle_submit(sm, session, spec, "idk")
    assert call_count == 2
    assert app.st.session_state.error  # InputError from strict parsing, not a clarification


def test_successful_extraction_resets_the_attempt_counter(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    sm.start(session)
    spec = sm.field_spec("var3_age")

    monkeypatch.setattr(
        app, "extract_numeric", lambda *a, **k: ExtractionOutcome(value=None, needs_clarification=True, llm_called=False)
    )
    monkeypatch.setattr(app, "clarify", lambda *a, **k: "please clarify")
    monkeypatch.setattr(
        app, "st", SimpleNamespace(session_state=_FakeSessionState(extraction_attempts={}, error=None))
    )

    app.handle_submit(sm, session, spec, "idk")
    assert app.st.session_state.extraction_attempts["var3_age"] == 1

    monkeypatch.setattr(
        app, "extract_numeric", lambda *a, **k: ExtractionOutcome(value=25, needs_clarification=False, llm_called=False)
    )
    app.handle_submit(sm, session, spec, "twenty five")

    assert app.st.session_state.extraction_attempts["var3_age"] == 0
    assert session.pending_candidate.extracted_value == 25
    assert session.pending_candidate.raw_transcript == "twenty five"  # original text, not "25.0"


def test_handle_submit_integer_field_end_to_end_with_real_parser(sm: StateMachine, monkeypatch):
    """Regression test: extract_numeric always returns a float, even for whole
    numbers ("twenty five" -> 25.0). handle_submit must format that for the integer
    field's strict parse rather than passing "25.0" straight through, which Python's
    int() rejects — this exact bug was caught by a live browser walkthrough."""
    session = new_session(session_id="test-session")
    sm.start(session)
    spec = sm.field_spec("var3_age")

    monkeypatch.setattr(
        app, "st", SimpleNamespace(session_state=_FakeSessionState(extraction_attempts={}, error=None))
    )

    app.handle_submit(sm, session, spec, "twenty five")

    assert app.st.session_state.error is None
    assert session.status == "awaiting_confirmation"
    assert session.pending_candidate.extracted_value == 25
    assert isinstance(session.pending_candidate.extracted_value, int)


# --- Live Ollama integration (skipped if not running locally) ------------------------


def _ollama_reachable(base_url: str = DEFAULT_BASE_URL, timeout: float = 1.0) -> bool:
    try:
        requests.get(f"{base_url}/api/tags", timeout=timeout)
        return True
    except requests.RequestException:
        return False


@pytest.mark.skipif(not _ollama_reachable(), reason="Ollama is not running locally")
def test_live_llm_handles_an_ambiguous_salary_reply_without_crashing():
    # No digits or number-words at all, so the deterministic parser is guaranteed to
    # miss and this genuinely exercises the live LLM fallback path.
    outcome = extract_numeric("not sure, whatever my payslip says", "monthly net salary in rupees", use_llm=True)
    assert outcome.llm_called is True
    assert outcome.value is not None or outcome.needs_clarification is True

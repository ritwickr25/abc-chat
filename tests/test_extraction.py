from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

import app
from llm.client import DEFAULT_BASE_URL, OllamaError
from llm.extraction import (
    ExtractionOutcome,
    extract_categorical,
    extract_fields_via_llm,
    extract_numeric,
    extract_via_llm,
    parse_numeric_words,
)
from orchestrator import confirmation
from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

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


# --- Categorical fuzzy matching: deterministic, never calls the LLM -----------------

VEHICLE_MAKES = ["NTORQ", "RAIDER", "RONIN", "APACHE", "ZEST", "JUPITER", "RADEON", "SPORT"]
EMPLOYMENT_TYPES = ["SAL", "SEP", "STU", "AGR", "PEN", "NONEARNMEM", "NREGI", "NPP"]


def test_extract_categorical_exact_match_never_calls_llm(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("extract_categorical must never call the LLM")

    monkeypatch.setattr("llm.extraction.generate", fail_if_called)

    outcome = extract_categorical("SAL", EMPLOYMENT_TYPES)

    assert outcome.value == "SAL"
    assert outcome.needs_clarification is False
    assert outcome.llm_called is False


def test_extract_categorical_is_case_insensitive():
    outcome = extract_categorical("sal", EMPLOYMENT_TYPES)
    assert outcome.value == "SAL"


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("salaried", "SAL"),
        ("student", "STU"),
        ("self employed", "SEP"),
    ],
)
def test_extract_categorical_matches_descriptive_phrasing(raw_text: str, expected: str):
    outcome = extract_categorical(raw_text, EMPLOYMENT_TYPES)
    assert outcome.value == expected


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        # BUILD_SPEC.md §10.1 "transcription-style errors" fixtures — plausible typos
        # too, not just STT artifacts.
        ("apachi", "APACHE"),
        ("in torque", "NTORQ"),
        ("jupiter", "JUPITER"),
    ],
)
def test_extract_categorical_tolerates_transcription_style_errors(raw_text: str, expected: str):
    outcome = extract_categorical(raw_text, VEHICLE_MAKES)
    assert outcome.value == expected


def test_extract_categorical_no_good_match_needs_clarification():
    outcome = extract_categorical("xyzzy qwerty", EMPLOYMENT_TYPES)
    assert outcome.value is None
    assert outcome.needs_clarification is True
    assert outcome.llm_called is False


def test_extract_categorical_empty_text_needs_clarification():
    outcome = extract_categorical("", EMPLOYMENT_TYPES)
    assert outcome.needs_clarification is True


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


# --- Chat orchestration: handle_chat_message / handle_chat_confirm / handle_chat_redo -


class _FakeSessionState(dict):
    """Minimal stand-in for st.session_state: supports the attribute-and-item access
    pattern the chat handlers use, without needing a running Streamlit app."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _fake_st(**extra):
    return SimpleNamespace(session_state=_FakeSessionState(history=[], error=None, **extra))


def test_handle_chat_message_extracts_multiple_fields_and_stages_batch(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")

    monkeypatch.setattr(
        app,
        "extract_fields_via_llm",
        lambda fields, text: {"var3_age": "25", "var2_employment_type": "salaried"},
    )
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "I'm 25 and salaried")

    assert session.status == "awaiting_confirmation"
    assert {c.field_name: c.extracted_value for c in session.pending_candidates} == {
        "var3_age": 25,
        "var2_employment_type": "SAL",
    }
    assert app.st.session_state.history[0] == {"role": "user", "text": "I'm 25 and salaried"}
    assert app.st.session_state.history[-1]["role"] == "assistant"


def test_handle_chat_message_no_extraction_asks_again(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")

    monkeypatch.setattr(app, "extract_fields_via_llm", lambda fields, text: {})
    monkeypatch.setattr(app, "ask_for_fields", lambda descriptions, fallback: fallback)
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "I want a loan")

    assert session.status == "collecting"
    assert session.pending_candidates == []
    assert app.st.session_state.history[-1]["role"] == "assistant"


def test_handle_chat_message_hard_exit_mid_batch_stops_immediately(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")

    monkeypatch.setattr(
        app,
        "extract_fields_via_llm",
        lambda fields, text: {"var3_age": "15", "var2_employment_type": "salaried"},
    )
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "I'm 15 and salaried")

    assert session.status == "exited"
    assert session.exit_reason == "exit_ineligible"
    assert session.collected == {}
    assert app.st.session_state.history[-1]["role"] == "assistant"


def test_handle_chat_message_rejects_hallucinated_numeric_value(sm: StateMachine, monkeypatch):
    """Regression test: a message with no numeric content at all ("No") must never
    resolve a numeric field, even if extract_fields_via_llm hallucinates a
    plausible-looking value for it — caught via a live browser walkthrough where
    the model invented an age from the reply "No". extract_numeric() alone can't
    catch this since the hallucinated span is well-formed; the fix is gating on
    whether the *original message* contains any numeral at all."""
    session = new_session(session_id="test-session")

    monkeypatch.setattr(app, "extract_fields_via_llm", lambda fields, text: {"var3_age": "28"})
    monkeypatch.setattr(app, "ask_for_fields", lambda descriptions, fallback: fallback)
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "No")

    assert session.status == "collecting"
    assert session.pending_candidates == []
    assert session.collected == {}


def test_handle_chat_message_accepts_numeric_value_when_message_has_a_number(sm: StateMachine, monkeypatch):
    """Sanity check that the hallucination guard doesn't over-trigger: a message
    that genuinely contains a number must still resolve normally."""
    session = new_session(session_id="test-session")

    monkeypatch.setattr(app, "extract_fields_via_llm", lambda fields, text: {"var3_age": "28"})
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "I'm 28 years old")

    assert session.status == "awaiting_confirmation"
    assert session.pending_candidates[0].extracted_value == 28


def test_handle_chat_message_skips_fields_that_fail_resolution(sm: StateMachine, monkeypatch):
    """One field resolves, one doesn't (fuzzy match too weak) — the batch still
    stages whatever did resolve rather than discarding the whole message."""
    session = new_session(session_id="test-session")

    monkeypatch.setattr(
        app,
        "extract_fields_via_llm",
        lambda fields, text: {"var3_age": "25", "var2_employment_type": "xyzzy qwerty"},
    )
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_message(sm, session, "I'm 25, not sure about work")

    assert session.status == "awaiting_confirmation"
    assert [c.field_name for c in session.pending_candidates] == ["var3_age"]


def test_handle_chat_confirm_commits_and_asks_for_remaining(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    candidates = [
        sm.resolve_field(session, "var3_age", "25"),
        sm.resolve_field(session, "var2_employment_type", "SAL"),
    ]
    confirmation.propose_many(session, candidates)

    monkeypatch.setattr(app, "ask_for_fields", lambda descriptions, fallback: fallback)
    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_confirm(sm, session, {"var3_age": 25, "var2_employment_type": "SAL"})

    assert session.collected == {"var3_age": 25, "var2_employment_type": "SAL"}
    assert session.status == "collecting"
    assert session.pending_candidates == []
    assert app.st.session_state.history[-1]["role"] == "assistant"


def test_handle_chat_confirm_reaching_all_fields_moves_to_scoring(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    session.collected = {
        "var3_age": 25,
        "var2_employment_type": "SAL",
        "var10_net_salary": 45000.0,
        "var4_pincode": "560001",
    }
    candidate = sm.resolve_field(session, "var12_vehicle_make", "APACHE")
    confirmation.propose_many(session, [candidate])

    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_confirm(sm, session, {"var12_vehicle_make": "APACHE"})

    assert session.status == "scoring"
    assert session.collected["var12_vehicle_make"] == "APACHE"


def test_handle_chat_confirm_raises_on_invalid_edit(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    candidate = sm.resolve_field(session, "var2_employment_type", "SAL")
    confirmation.propose_many(session, [candidate])

    monkeypatch.setattr(app, "st", _fake_st())

    with pytest.raises(InputError):
        app.handle_chat_confirm(sm, session, {"var2_employment_type": "RETIRED"})

    assert session.collected == {}
    assert session.status == "awaiting_confirmation"  # batch untouched, nothing committed


def test_handle_chat_confirm_hard_exit_on_edit(sm: StateMachine, monkeypatch):
    session = new_session(session_id="test-session")
    candidate = sm.resolve_field(session, "var3_age", "25")
    confirmation.propose_many(session, [candidate])

    monkeypatch.setattr(app, "st", _fake_st())

    app.handle_chat_confirm(sm, session, {"var3_age": 15})

    assert session.status == "exited"
    assert session.exit_reason == "exit_ineligible"
    assert session.collected == {}


def test_handle_chat_redo_clears_batch_and_advances_turn_index(sm: StateMachine):
    session = new_session(session_id="test-session")
    candidate = sm.resolve_field(session, "var3_age", "25")
    confirmation.propose_many(session, [candidate])
    starting_turn = session.turn_index

    app.handle_chat_redo(sm, session)

    assert session.pending_candidates == []
    assert session.status == "collecting"
    assert session.turn_index == starting_turn + 1


# --- Multi-field extraction: routing only, real resolution still deterministic-first -

AGE_FIELD = ("var3_age", "age in years", "integer", None)
EMPLOYMENT_FIELD = ("var2_employment_type", "employment type", "categorical", EMPLOYMENT_TYPES)
SALARY_FIELD = ("var10_net_salary", "monthly net salary in rupees", "numeric", None)
PINCODE_FIELD = ("var4_pincode", "6-digit pincode", "string", None)


def test_extract_fields_via_llm_returns_empty_dict_for_no_fields():
    assert extract_fields_via_llm([], "I'm 25") == {}


def test_extract_fields_via_llm_routes_multiple_fields(monkeypatch):
    def fake_generate(prompt, model, params, **kwargs):
        assert "var3_age" in prompt
        assert "var2_employment_type" in prompt
        return '{"values": {"var3_age": "25", "var2_employment_type": "salaried"}}'

    monkeypatch.setattr("llm.extraction.generate", fake_generate)

    result = extract_fields_via_llm([AGE_FIELD, EMPLOYMENT_FIELD], "I'm 25 and salaried")

    assert result == {"var3_age": "25", "var2_employment_type": "salaried"}


def test_extract_fields_via_llm_drops_null_and_unlisted_fields(monkeypatch):
    monkeypatch.setattr(
        "llm.extraction.generate",
        lambda *a, **k: '{"values": {"var3_age": "25", "var10_net_salary": null, "var99_unknown": "x"}}',
    )

    result = extract_fields_via_llm([AGE_FIELD, SALARY_FIELD], "I'm 25")

    assert result == {"var3_age": "25"}


def test_extract_fields_via_llm_malformed_json_never_crashes(monkeypatch):
    monkeypatch.setattr("llm.extraction.generate", lambda *a, **k: "not json {{{")

    result = extract_fields_via_llm([AGE_FIELD], "I'm 25")

    assert result == {}


def test_extract_fields_via_llm_unreachable_ollama_never_crashes(monkeypatch):
    def raise_ollama_error(*args, **kwargs):
        raise OllamaError("connection refused")

    monkeypatch.setattr("llm.extraction.generate", raise_ollama_error)

    result = extract_fields_via_llm([AGE_FIELD], "I'm 25")

    assert result == {}


def test_extract_fields_via_llm_coerces_numeric_json_values_to_str(monkeypatch):
    monkeypatch.setattr("llm.extraction.generate", lambda *a, **k: '{"values": {"var3_age": 25}}')

    result = extract_fields_via_llm([AGE_FIELD], "I'm 25")

    assert result == {"var3_age": "25"}
    assert isinstance(result["var3_age"], str)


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

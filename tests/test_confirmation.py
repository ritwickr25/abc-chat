import re
from pathlib import Path

import pytest

from orchestrator import confirmation
from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
STATE_MACHINE_SOURCE = Path(__file__).resolve().parent.parent / "src" / "orchestrator" / "state_machine.py"


@pytest.fixture
def sm() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


def test_no_value_reaches_collected_without_confirm(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    sm.submit(session, "25")

    assert session.status == "awaiting_confirmation"
    assert session.collected == {}
    assert session.pending_candidate.field_name == "var3_age"
    assert session.pending_candidate.extracted_value == 25


def test_confirm_commits_the_extracted_value_unedited(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")

    sm.confirm(session)

    assert session.collected["var3_age"] == 25
    assert session.pending_candidate is None
    assert session.status == "collecting"
    assert session.pending_field == "var2_employment_type"


def test_editing_the_value_in_confirm_overrides_extracted_value(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")  # extracted_value == 25

    sm.confirm(session, value=30)  # user edited the card before confirming

    assert session.collected["var3_age"] == 30


def test_redo_discards_candidate_without_touching_collected(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")

    sm.redo(session)

    assert session.pending_candidate is None
    assert session.status == "collecting"
    assert session.pending_field == "var3_age"
    assert session.collected == {}

    # the field is still answerable after redo
    sm.submit(session, "31")
    sm.confirm(session)
    assert session.collected["var3_age"] == 31


def test_branch_follows_the_confirmed_edited_value_not_the_original(sm: StateMachine):
    """Submitted SAL (no branch), but the user edits it to STU on the confirmation
    card — the flow must branch on what was actually confirmed."""
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "20")
    sm.confirm(session)

    sm.submit(session, "SAL")
    sm.confirm(session, value="STU")

    assert session.collected["var2_employment_type"] == "STU"
    assert session.pending_field == "var4_pincode"  # STU's branch target


def test_editing_to_an_out_of_range_value_still_exits(sm: StateMachine):
    """Age 25 was valid at submit time; editing it down to 15 on the card must
    still trigger the same early exit as if 15 had been typed originally."""
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")

    sm.confirm(session, value=15)

    assert session.status == "exited"
    assert session.exit_reason == "exit_ineligible"
    assert session.collected == {}


def test_editing_to_an_invalid_categorical_value_raises(sm: StateMachine):
    """A selectbox constrains what the UI can submit, but confirm() must still
    reject an out-of-allowed-list value if it ever reaches it directly."""
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")
    sm.confirm(session)
    sm.submit(session, "SAL")

    with pytest.raises(InputError):
        sm.confirm(session, value="RETIRED")


def test_editing_to_a_pattern_mismatched_string_raises(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "20")
    sm.confirm(session)
    sm.submit(session, "STU")  # branches straight to var4_pincode
    sm.confirm(session)
    sm.submit(session, "560001")

    with pytest.raises(InputError):
        sm.confirm(session, value="not-six-digits")


def test_confirm_without_a_pending_candidate_raises(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    with pytest.raises(RuntimeError):
        sm.confirm(session)


def test_redo_without_a_pending_candidate_raises(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    with pytest.raises(RuntimeError):
        sm.redo(session)


def test_confirmation_commit_raises_without_a_pending_candidate():
    """The gate itself refuses to write collected if nothing was ever proposed —
    it cannot be bypassed by calling commit() directly either."""
    session = new_session(session_id="test-session")

    with pytest.raises(RuntimeError):
        confirmation.commit(session, "anything")

    assert session.collected == {}


def test_state_machine_never_writes_collected_directly():
    """Static check that confirmation.commit()/commit_many() are the only write
    paths: state_machine.py itself must never assign into session.collected.
    Reads (e.g. remaining_fields() checking what's already collected) are fine —
    only assignment is checked."""
    source = STATE_MACHINE_SOURCE.read_text()
    assert not re.search(r"\.collected\[[^\]]*\]\s*=(?!=)", source)
    assert ".collected.update" not in source


def test_full_flow_via_submit_confirm_reaches_scoring(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    for raw_value in ["25", "SAL", "45000", "560001", "APACHE"]:
        sm.submit(session, raw_value)
        sm.confirm(session)

    assert session.status == "scoring"
    assert session.collected == {
        "var3_age": 25,
        "var2_employment_type": "SAL",
        "var10_net_salary": 45000.0,
        "var4_pincode": "560001",
        "var12_vehicle_make": "APACHE",
    }


def test_propose_many_stages_multiple_candidates_without_touching_collected(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    candidates = [
        sm.resolve_field(session, "var3_age", "25"),
        sm.resolve_field(session, "var2_employment_type", "SAL"),
    ]

    confirmation.propose_many(session, candidates)

    assert session.status == "awaiting_confirmation"
    assert session.collected == {}
    assert [c.field_name for c in session.pending_candidates] == ["var3_age", "var2_employment_type"]


def test_propose_many_rejects_empty_list(sm: StateMachine):
    session = new_session(session_id="test-session")
    with pytest.raises(ValueError):
        confirmation.propose_many(session, [])


def test_commit_many_writes_all_values_and_clears_batch(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    candidates = [
        sm.resolve_field(session, "var3_age", "25"),
        sm.resolve_field(session, "var2_employment_type", "SAL"),
    ]
    confirmation.propose_many(session, candidates)

    committed = confirmation.commit_many(session, {"var3_age": 25, "var2_employment_type": "SAL"})

    assert set(committed) == {"var3_age", "var2_employment_type"}
    assert session.collected == {"var3_age": 25, "var2_employment_type": "SAL"}
    assert session.pending_candidates == []


def test_commit_many_raises_without_a_pending_batch(sm: StateMachine):
    session = new_session(session_id="test-session")
    with pytest.raises(RuntimeError):
        confirmation.commit_many(session, {"var3_age": 25})
    assert session.collected == {}


def test_discard_many_clears_batch_without_committing(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    candidates = [sm.resolve_field(session, "var3_age", "25")]
    confirmation.propose_many(session, candidates)

    confirmation.discard_many(session)

    assert session.pending_candidates == []
    assert session.status == "collecting"
    assert session.collected == {}


def test_discard_many_raises_without_a_pending_batch(sm: StateMachine):
    session = new_session(session_id="test-session")
    with pytest.raises(RuntimeError):
        confirmation.discard_many(session)

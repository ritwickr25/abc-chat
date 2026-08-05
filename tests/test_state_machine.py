from pathlib import Path

import pytest

from orchestrator.session import new_session
from orchestrator.state_machine import InputError, StateMachine

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@pytest.fixture
def sm() -> StateMachine:
    return StateMachine(CONFIG_DIR / "flow.yaml", CONFIG_DIR / "templates.yaml")


def run_flow(sm: StateMachine, answers: dict[str, str]):
    """Drive the flow end to end, confirming each answer as-is (no edits)."""
    session = new_session(session_id="test-session")
    sm.start(session)
    while session.status in ("collecting", "awaiting_confirmation"):
        if session.status == "collecting":
            sm.submit(session, answers[session.pending_field])
        else:
            sm.confirm(session)
    return session


def test_happy_path_completes_and_collects_all_fields(sm: StateMachine):
    session = run_flow(
        sm,
        {
            "var3_age": "25",
            "var2_employment_type": "SAL",
            "var10_net_salary": "45000",
            "var4_pincode": "560001",
            "var12_vehicle_make": "APACHE",
        },
    )

    assert session.status == "scoring"
    assert session.collected == {
        "var3_age": 25,
        "var2_employment_type": "SAL",
        "var10_net_salary": 45000.0,
        "var4_pincode": "560001",
        "var12_vehicle_make": "APACHE",
    }


def test_out_of_range_age_triggers_early_exit(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    sm.submit(session, "15")

    assert session.status == "exited"
    assert session.exit_reason == "exit_ineligible"
    assert session.pending_field is None
    assert session.collected == {}


def test_over_range_age_also_triggers_early_exit(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    sm.submit(session, "61")

    assert session.status == "exited"
    assert session.exit_reason == "exit_ineligible"


def test_student_employment_branches_past_salary_question(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    sm.submit(session, "20")  # var3_age
    sm.confirm(session)
    sm.submit(session, "STU")  # var2_employment_type -> branches to var4_pincode
    sm.confirm(session)

    assert session.pending_field == "var4_pincode"
    assert "var10_net_salary" not in session.collected

    sm.submit(session, "560001")
    sm.confirm(session)
    sm.submit(session, "JUPITER")
    sm.confirm(session)

    assert session.status == "scoring"
    assert "var10_net_salary" not in session.collected


def test_malformed_input_does_not_advance_or_crash(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)

    with pytest.raises(InputError):
        sm.submit(session, "not a number")

    assert session.status == "collecting"
    assert session.pending_field == "var3_age"
    assert session.collected == {}


def test_invalid_categorical_choice_is_rejected(sm: StateMachine):
    session = new_session(session_id="test-session")
    sm.start(session)
    sm.submit(session, "25")
    sm.confirm(session)

    with pytest.raises(InputError):
        sm.submit(session, "RETIRED")

    assert session.status == "collecting"
    assert session.pending_field == "var2_employment_type"


def test_adding_field_to_flow_changes_flow_with_zero_code_changes(tmp_path: Path):
    flow_yaml = tmp_path / "flow.yaml"
    templates_yaml = tmp_path / "templates.yaml"

    flow_yaml.write_text(
        """
fields:
  - name: var3_age
    prompt_template: ask_age
    type: integer
    validation: {min: 18, max: 60}
    on_validation_fail: exit_ineligible
  - name: var99_new_field
    prompt_template: ask_new_field
    type: string
"""
    )
    templates_yaml.write_text(
        """
questions:
  ask_age: "What is your age?"
  ask_new_field: "A brand new question with no code changes."
exits:
  exit_ineligible: "Not eligible."
completion:
  collected: "Done."
"""
    )

    sm = StateMachine(flow_yaml, templates_yaml)
    session = new_session(session_id="test-session")
    sm.start(session)

    sm.submit(session, "25")
    sm.confirm(session)
    assert session.pending_field == "var99_new_field"
    assert sm.current_question(session) == "A brand new question with no code changes."

    sm.submit(session, "hello")
    sm.confirm(session)
    assert session.status == "scoring"
    assert session.collected["var99_new_field"] == "hello"

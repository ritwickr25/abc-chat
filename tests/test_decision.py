from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from decision.client import ModelServiceUnavailable, ModelValidationError, get_score
from decision.rules import decide, load_settings
from features.assembler import assemble_features
from orchestrator.session import new_session
from stubs.dummy_model_api import app as dummy_app

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def test_decide_approves_at_or_above_threshold():
    decision = decide(probability=0.8, threshold=0.8, model_version="v", latency_ms=1)
    assert decision.label == "APPROVED"
    assert decision.template_id == "decision_approved"


def test_decide_declines_below_threshold():
    decision = decide(probability=0.79, threshold=0.8, model_version="v", latency_ms=1)
    assert decision.label == "DECLINED"
    assert decision.template_id == "decision_declined"


def test_threshold_change_flips_borderline_decision():
    probability = 0.5
    assert decide(probability, threshold=0.4, model_version="v", latency_ms=1).label == "APPROVED"
    assert decide(probability, threshold=0.6, model_version="v", latency_ms=1).label == "DECLINED"


def test_assemble_features_passes_through_collected_dict():
    session = new_session(session_id="s1")
    session.collected = {"var3_age": 25}

    features = assemble_features(session)

    assert features == {"var3_age": 25}
    features["var3_age"] = 99
    assert session.collected["var3_age"] == 25  # returned dict is a copy, not aliased


def test_load_settings_reads_threshold_from_yaml(tmp_path: Path):
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text("decision:\n  threshold: 0.42\n")

    settings = load_settings(settings_path)

    assert settings["decision"]["threshold"] == 0.42


def test_repo_settings_yaml_has_threshold_and_model_service():
    settings = load_settings(CONFIG_DIR / "settings.yaml")
    assert 0.0 <= settings["decision"]["threshold"] <= 1.0
    assert settings["model_service"]["base_url"]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def running_dummy_api():
    port = _free_port()
    config = uvicorn.Config(dummy_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("dummy model API did not start in time")

    yield f"http://127.0.0.1:{port}"

    server.should_exit = True
    thread.join(timeout=5)


def test_get_score_is_deterministic_for_same_session_id(running_dummy_api):
    first = get_score(running_dummy_api, "session-abc", {"var3_age": 25})
    second = get_score(running_dummy_api, "session-abc", {"var3_age": 30})

    assert first.probability == second.probability
    assert first.model_version == "v0.1-stub"


def test_get_score_differs_across_session_ids(running_dummy_api):
    first = get_score(running_dummy_api, "session-a", {})
    second = get_score(running_dummy_api, "session-b", {})

    assert first.probability != second.probability


def test_get_score_raises_validation_error_on_empty_session_id(running_dummy_api):
    with pytest.raises(ModelValidationError):
        get_score(running_dummy_api, "", {})


def test_get_score_fails_closed_when_service_unreachable():
    dead_port = _free_port()  # nothing listening on this port

    with pytest.raises(ModelServiceUnavailable):
        get_score(f"http://127.0.0.1:{dead_port}", "session-x", {}, timeout=1)


def test_full_flow_reaches_same_decision_for_same_session_and_inputs(running_dummy_api):
    """End-to-end: collected fields -> features -> model service -> decision,
    reproducible for a fixed session_id and inputs (Phase 2 acceptance criterion)."""
    settings = load_settings(CONFIG_DIR / "settings.yaml")
    threshold = settings["decision"]["threshold"]

    session = new_session(session_id="reproducible-session")
    session.collected = {
        "var3_age": 25,
        "var2_employment_type": "SAL",
        "var10_net_salary": 45000.0,
        "var4_pincode": "560001",
        "var12_vehicle_make": "APACHE",
    }

    decisions = []
    for _ in range(2):
        features = assemble_features(session)
        result = get_score(running_dummy_api, session.session_id, features)
        decisions.append(decide(result.probability, threshold, result.model_version, latency_ms=0))

    assert decisions[0].label == decisions[1].label
    assert decisions[0].label in ("APPROVED", "DECLINED")

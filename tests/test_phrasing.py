from llm.client import OllamaError
from llm.phrasing import FALLBACK_CLARIFICATION, ask_for_fields, build_fallback_ask, clarify


def test_build_fallback_ask_single_question_unchanged():
    assert build_fallback_ask(["What is your age?"]) == "What is your age?"


def test_build_fallback_ask_joins_multiple_questions():
    result = build_fallback_ask(["What is your age?", "What is your employment type?"])
    assert "What is your age?" in result
    assert "What is your employment type?" in result


def test_build_fallback_ask_empty_list():
    assert build_fallback_ask([]) == ""


def test_ask_for_fields_empty_descriptions_returns_empty_string():
    assert ask_for_fields([], "fallback") == ""


def test_ask_for_fields_falls_back_when_ollama_unreachable(monkeypatch):
    def raise_ollama_error(*args, **kwargs):
        raise OllamaError("connection refused")

    monkeypatch.setattr("llm.phrasing.generate", raise_ollama_error)

    result = ask_for_fields(["age in years"], "fallback text")

    assert result == "fallback text"


def test_ask_for_fields_falls_back_when_output_is_unsafe(monkeypatch):
    monkeypatch.setattr("llm.phrasing.generate", lambda *a, **k: "Your chances of approval look great!")

    result = ask_for_fields(["age in years"], "fallback text")

    assert result == "fallback text"


def test_ask_for_fields_falls_back_when_response_is_empty(monkeypatch):
    monkeypatch.setattr("llm.phrasing.generate", lambda *a, **k: "   ")

    result = ask_for_fields(["age in years"], "fallback text")

    assert result == "fallback text"


def test_ask_for_fields_uses_safe_llm_response(monkeypatch):
    monkeypatch.setattr(
        "llm.phrasing.generate", lambda *a, **k: "Could you share your age and employment type?"
    )

    result = ask_for_fields(["age in years", "employment type"], "fallback text")

    assert result == "Could you share your age and employment type?"


def test_clarify_falls_back_when_output_is_unsafe(monkeypatch):
    monkeypatch.setattr("llm.phrasing.generate", lambda *a, **k: "You probably won't qualify given that.")

    result = clarify("age in years", "idk")

    assert result == FALLBACK_CLARIFICATION


def test_clarify_falls_back_when_ollama_unreachable(monkeypatch):
    def raise_ollama_error(*args, **kwargs):
        raise OllamaError("connection refused")

    monkeypatch.setattr("llm.phrasing.generate", raise_ollama_error)

    result = clarify("age in years", "idk")

    assert result == FALLBACK_CLARIFICATION

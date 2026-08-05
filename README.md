# ABC Credit — Voice/Text Loan Application Chatbot

A conversational front end for a loan approval flow. It collects applicant data
through a guided, confirmable chat, sends it to a model service for scoring, and
applies a threshold to produce an APPROVED/DECLINED decision — all in plain
Python, outside any LLM call. The LLM's only job is to help parse messy free-text
answers into clean values; it never sees the probability or threshold, never
generates a decision or a reason, and never comments on approval odds.

Full design rationale and the phase-by-phase build plan live in
[BUILD_SPEC.md](BUILD_SPEC.md) — read that first if you're extending this.
Agent-specific working rules are in [CLAUDE.md](CLAUDE.md).

## What's implemented right now

- **Guided conversation** — question flow, branching, and early-exit rules are
  all defined in [config/flow.yaml](config/flow.yaml), not code.
- **Confirmation gate** — nothing is saved until you explicitly confirm it.
  Every answer can be edited or redone before it commits.
- **Free-text understanding** — numeric answers ("twenty five", "45k-ish") and
  categorical answers ("I'm salaried", "apachi") are both resolved into clean
  values: numbers via a deterministic parser (LLM fallback only when ambiguous),
  categories via fuzzy matching against the allowed list (no LLM involved at all).
- **Chat-style history** — confirmed turns render as a running transcript.
- **Scoring + decision** — calls a model service, applies `probability >= threshold`,
  and fails closed (no decision, ever) if that service is unreachable.

**Not implemented yet:** voice input/output, the guardrails layer (injection
screening, banned-language filters), structured audit logging, and the real
(non-dummy) scoring model. See BUILD_SPEC.md §7 for the remaining phases.

## Architecture at a glance

```
config/flow.yaml, templates.yaml, settings.yaml   — all conversational + policy config
stubs/dummy_model_api.py                          — fake FastAPI scoring service
src/
  orchestrator/   — state machine, confirmation gate, session state
  llm/            — Ollama client, extraction (parser + LLM fallback), phrasing
  features/       — session -> model input frame
  decision/       — calls the model service, applies the threshold
  app.py          — Streamlit UI
tests/            — pytest suite (60 tests as of the last commit)
```

## Prerequisites

- **Python 3.11+**
- **[Ollama](https://ollama.com)** — for the LLM extraction fallback and
  clarification phrasing. Free-text numeric/categorical parsing mostly avoids
  needing it (deterministic parser/fuzzy-match handle the common case), but the
  app will hang waiting on it if it's not running and a field needs the fallback.

## Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/ritwickr25/abc-chat.git
cd abc-chat

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install Ollama and pull the model (~4.7GB download, one-time)
#    See https://ollama.com/download for your platform.
ollama pull qwen2.5:7b-instruct-q4_K_M

# Ollama runs as a background service after install — confirm it's up:
curl http://127.0.0.1:11434/api/tags
```

## Running it

Two local services need to be up before the app itself: the dummy model API
and Ollama (already running as a service after install). Then the Streamlit app.

```bash
# Terminal 1 — dummy scoring service (port 8000)
python -m uvicorn stubs.dummy_model_api:app --host 127.0.0.1 --port 8000

# Terminal 2 — the chatbot itself (port 8501)
streamlit run src/app.py
```

Open **http://localhost:8501**. Answers are free text or dropdowns depending on
the field; everything routes through a confirmation card before it's saved.

`config/settings.yaml` points the app at the model service (`http://127.0.0.1:8000`
by default) and sets the decision threshold (`0.5` by default) — both are
read once at startup, so change them before launching, not while it's running.

## Running the tests

```bash
pytest
```

60 tests as of the last commit. A few notes:
- Most of the suite runs offline — the deterministic parser and fuzzy-matcher
  don't need Ollama, and the decision-layer tests spin up their own throwaway
  FastAPI instance rather than depending on `stubs/dummy_model_api.py` being
  up separately.
- One test (`test_live_llm_handles_an_ambiguous_salary_reply_without_crashing`)
  only runs if Ollama is reachable on `localhost:11434`; it's skipped
  automatically otherwise, so a missing Ollama install won't fail the suite.

## Licensing

Every dependency is checked against an approved/banned list before it's added —
see [LICENSES.md](LICENSES.md). The whole stack is intentionally free and
open source under permissive licenses (MIT/Apache 2.0/BSD).

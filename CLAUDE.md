# ABC Credit Voice Chatbot — Agent Instructions

Read BUILD_SPEC.md before making changes. It is the source of truth.

## Never do these

- Never let an LLM produce, influence, or predict the approve/decline decision
- Never pass the probability score or threshold into any prompt
- Never generate reasons for a decision — use templates.yaml only
- Never reference Gender or Age in generated conversational text
- Never write a transcribed value to SessionState.collected without user confirmation
- Never persist raw audio to disk, logs, or any external service
- Never store verbatim transcripts of PII-flagged fields
- Never make voice the only input path — typing is always available
- Never reimplement preprocessing by hand — load the training pipeline artifact
- Never hardcode the question flow — it lives in config/flow.yaml
- Never approve when the model service is unreachable — fail closed
- Never add a dependency without checking it against the §12 licensing audit

## Always do these

- Temperature 0.0 for extraction; validate output with Pydantic
- Prefer deterministic parsers (numeric, fuzzy match) over LLM calls
- Set condition_on_previous_text=False on all Whisper calls
- Show both the transcript and the extracted value on the confirmation card
- Log every turn per the schema in BUILD_SPEC.md §9
- Mask PII before any write
- Add a test for each new field type, guardrail rule, or audio condition

## Working style

- One build phase per session; do not skip ahead
- Run the full test suite before declaring a phase complete
- Prompts are versioned files under src/llm/prompts/ — bump the version on any edit

## Current status

- Phase 1 (skeleton flow, text only, no LLM, no model) — complete
- Phase 2 (dummy model wired end to end) — complete
- Phase 3 (confirmation gate, text only) — complete
- Phase 4 (LLM interaction layer, Ollama + Qwen2.5-7B-Instruct Q4_K_M) — complete
- Phase 5 onward — not started

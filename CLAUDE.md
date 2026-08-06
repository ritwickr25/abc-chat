# ABC Credit Voice Chatbot — Agent Instructions

Read BUILD_SPEC.md before making changes. It is the source of truth.

## Never do these

- Never let an LLM produce, influence, or predict the approve/decline decision
- Never pass the probability score or threshold into any prompt
- Never generate reasons for a decision — use templates.yaml only
- Never let generated conversational text comment on Gender or Age (e.g. "too old",
  "at your age") — legitimately *asking for* the age field ("What is your age?") is
  required data collection, not commentary, and is fine; see
  src/guardrails/output_filters.py for the enforced distinction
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
- Phase 5 onward (voice) — not started, on hold at user request

### Deviation from BUILD_SPEC.md's original UI: natural multi-field chat

At user request, app.py no longer drives the spec's one-field-at-a-time wizard
(ask → confirm → next field, strictly sequential via `session.pending_field`). It's a
real chat now: `st.chat_input` lets the user say anything ("I want a loan, I'm 25 and
salaried"), a multi-field LLM call (`llm.extraction.extract_fields_via_llm`) identifies
which still-missing fields the message answers, and a **consolidated** confirmation
card shows everything extracted from that message at once before it commits.

What this changed:
- `StateMachine.remaining_fields()` / `resolve_field()` / `revalidate_many()` — new,
  order-independent field resolution (any field can be answered any time, not just
  "the" pending one).
- `confirmation.propose_many()` / `commit_many()` / `discard_many()` — batch versions
  of the confirmation gate. The gate itself (nothing reaches `collected` without
  confirmation) is unchanged, just batched.
- `llm/phrasing.ask_for_fields()` — natural "what's still missing" follow-ups, built
  from templates.yaml's fixed questions as an always-safe fallback, LLM-smoothed and
  filtered on top.
- `src/guardrails/output_filters.py` — pulled forward from Phase 6. A looser
  conversation gives the LLM more surface area to violate the rules above (decision
  commentary, protected-attribute mentions), so this is now load-bearing, not
  optional. Every LLM-generated conversational string (`ask_for_fields`, `clarify`)
  is checked before being shown; a failure falls back to fixed template text.

What's preserved, unused by the current UI but intentionally not deleted:
`StateMachine.submit()`/`confirm()`/`redo()` (the original sequential engine) and
`llm.phrasing.clarify()` (single-field clarification) — both still fully tested. If
Phase 5 (voice) resumes and wants one-question-at-a-time confirmation per the
original spec design, this is still there rather than needing to be rebuilt.

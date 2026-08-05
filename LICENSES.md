# Licensing audit

Every dependency added to this project must appear here with its license, checked
against the approved/banned lists in `BUILD_SPEC.md` §12 before it is added.

## In use (Phase 1-4, plus rapidfuzz pulled forward from Phase 5)

| Component | License | Purpose |
|---|---|---|
| [Streamlit](https://github.com/streamlit/streamlit) | Apache 2.0 | UI entrypoint (`src/app.py`) |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | Loads `config/flow.yaml`, `config/templates.yaml`, `config/settings.yaml` |
| [pytest](https://github.com/pytest-dev/pytest) | MIT | Test runner |
| [FastAPI](https://github.com/tiangolo/fastapi) | MIT | `stubs/dummy_model_api.py` |
| [Pydantic](https://github.com/pydantic/pydantic) | MIT | Request/response schema for the dummy model API and `src/llm/extraction.py` |
| [Uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause | ASGI server for FastAPI (dev/test only, plus Streamlit's own server) |
| [Requests](https://github.com/psf/requests) | Apache 2.0 | `src/decision/client.py` calls the model service; `src/llm/client.py` calls Ollama |
| [Ollama](https://github.com/ollama/ollama) | MIT | Local LLM serving, called via its REST API from `src/llm/client.py` |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (Q4_K_M) | Apache 2.0 | Extraction (`src/llm/extraction.py`) and clarification phrasing (`src/llm/phrasing.py`) |
| [rapidfuzz](https://github.com/rapidfuzz/RapidFuzz) | MIT | `extract_categorical()` in `src/llm/extraction.py` — fuzzy-matches free-typed categorical answers against `flow.yaml`'s `allowed` list, no LLM involved (BUILD_SPEC.md §5.4). Pulled forward from Phase 5 at user request so categorical fields could be free text instead of dropdown-only. |

## Reserved for later phases (per BUILD_SPEC.md §12, not yet added)

| Component | License | Phase |
|---|---|---|
| faster-whisper / CTranslate2 | MIT | Phase 5 |
| Silero VAD | MIT | Phase 5 |
| word2number | MIT | Phase 5 (Phase 4's numeric parser is a small hand-rolled digit/English-number-word matcher — Indian numeral forms like lakh/crore need the real library) |
| Piper TTS | MIT | Phase 5 (optional) |

## Banned — do not add

| Component | Why |
|---|---|
| Coqui XTTS-v2 | Coqui Public Model License — non-commercial only |
| Llama 3.x | Meta community license, not OSI-approved open source |
| ElevenLabs, Deepgram, AssemblyAI, Google STT, Azure Speech | Paid proprietary APIs |
| OpenAI Whisper API | Paid; use the open weights locally instead |

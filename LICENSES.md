# Licensing audit

Every dependency added to this project must appear here with its license, checked
against the approved/banned lists in `BUILD_SPEC.md` §12 before it is added.

## In use (Phase 1)

| Component | License | Purpose |
|---|---|---|
| [Streamlit](https://github.com/streamlit/streamlit) | Apache 2.0 | UI entrypoint (`src/app.py`) |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | Loads `config/flow.yaml`, `config/templates.yaml` |
| [pytest](https://github.com/pytest-dev/pytest) | MIT | Test runner |

## Reserved for later phases (per BUILD_SPEC.md §12, not yet added)

| Component | License | Phase |
|---|---|---|
| FastAPI / Pydantic | MIT | Phase 2 |
| faster-whisper / CTranslate2 | MIT | Phase 5 |
| Silero VAD | MIT | Phase 5 |
| rapidfuzz | MIT | Phase 4/5 |
| word2number | MIT | Phase 4/5 |
| Piper TTS | MIT | Phase 5 (optional) |
| Ollama | MIT | Phase 4 |
| Qwen2.5-7B-Instruct | Apache 2.0 | Phase 4 |

## Banned — do not add

| Component | Why |
|---|---|
| Coqui XTTS-v2 | Coqui Public Model License — non-commercial only |
| Llama 3.x | Meta community license, not OSI-approved open source |
| ElevenLabs, Deepgram, AssemblyAI, Google STT, Azure Speech | Paid proprietary APIs |
| OpenAI Whisper API | Paid; use the open weights locally instead |

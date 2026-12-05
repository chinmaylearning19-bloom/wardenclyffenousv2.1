# Wardenclyffe NOUS v2.1

A simplified, dual-track conversational AI built from the Wardenclyffe / NOUSChatbot v2 Technical PRD:

- **Gemini 4 Hydrogen (`gemini-4-hydrogen`)** via `google-genai >= 2.34.0` using `thinking_level` (`LOW`, `MEDIUM`, `HIGH`, `XHIGH`) and live `/api/health` diagnostics + optional in-UI API key modal.
- **Domain Classifier:** Routes requests as `SCIENTIFIC`, `GENERALISED`, `MIXED` (split + merged), or `UNCERTAIN` (1 focused clarifying question).
- **Dual-Track Thompson Sampling Routers:** Isolated `scientific_router` and `general_router` (`SYMBOLIC` / `HYBRID` / `LLM`), plus separated Scientific & Generalised memory stores.
- **Feynman Style (Scientific Queries Only):** Levels 1–4 (`1: Intuitive`, `2: Conceptual + Math [Default]`, `3: Formal Derivation`, `4: Research-Level`) grounded by the 14 protected physics theorems. Generalised queries respond in direct Plain English.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env
# Set a valid GEMINI_API_KEY in .env (or enter it in the UI header modal)
python -X utf8 app.py
```

## Tests
```bash
python -X utf8 tests/test_v21_suite.py
python -X utf8 tests/run_evaluation_corpus.py
```

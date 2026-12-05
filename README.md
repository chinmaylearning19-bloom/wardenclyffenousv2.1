# Wardenclyffe NOUS v2.1

A dual-track, physics-grounded conversational reasoning application improving upon **Wardenclyffe / NOUS v2.0** with a four-plane architecture, `gemini-4-hydrogen` adapter (`thinking_level`), isolated Scientific and Generalised Thompson Sampling routers, Feynman Levels 1–4 response policies, gated Layer 2 knowledge promotion, and a write-locked 14-theorem Layer 1 physics core.

## Quickstart
```bash
pip install -r requirements.txt
cp .env.example .env
# Add a valid GEMINI_API_KEY to .env
python -X utf8 app.py
```
Open `http://127.0.0.1:5070`.

## Running Tests & Evaluation Corpus
```bash
python -X utf8 tests/test_v21_suite.py
python -X utf8 tests/run_evaluation_corpus.py
```

See [ARCHITECTURE_AUDIT.md](./ARCHITECTURE_AUDIT.md) for the Phase 0 baseline audit and [RELEASE_REPORT.md](./RELEASE_REPORT.md) for the AC-01..AC-24 verification matrix and operator runbook.

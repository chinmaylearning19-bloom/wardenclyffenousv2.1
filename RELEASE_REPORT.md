# Wardenclyffe NOUS v2.1 — Release Report & Operator Runbook

**Release:** `wardenclyffe-nous-v2.1` (`2.1.0`)  
**Date:** 2026-12-05  
**Target Model:** `gemini-4-hydrogen` via `google-genai 3.7.0`

---

## 1. Acceptance Criteria Matrix (AC-01 .. AC-24)

| ID | Verification Status | Evidence / Implementation |
|---|---|---|
| AC-01 | Verified (Mocked SDK + Config) | `nous_v21/hydrogen_model_adapter.py` targets `gemini-4-hydrogen` via `google-genai 3.7.0` (`test_ac01_ac02_...` passed; live API call requires setting a non-leaked `GEMINI_API_KEY` in `.env`). |
| AC-02 | Verified | Enforces `LOW`/`MEDIUM`/`HIGH`/`XHIGH`; rejects `MINIMAL`; strips `temperature`, `top_p`, `top_k`, `thinking_budget`, `frequency_penalty`, `presence_penalty`, `candidate_count > 1`. |
| AC-03 | Verified | `nous_v21/domain_classifier.py` classifies `SCIENTIFIC`, `GENERALISED`, `MIXED`, `UNCERTAIN` prior to routing. |
| AC-04 | Verified | Confidence and `reason_codes` stored in `DomainClassification` and logged via `AuditLogger`. |
| AC-05 | Verified | `MIXED` queries decompose into ordered `SubQuestion`s and pass `merge_mixed_responses` provenance & consistency checks. |
| AC-06 | Verified | `nous_v21/response_policy.py` supports Feynman Levels 1–4 with Level 2 default. |
| AC-07 | Verified | Generalised track uses Plain English instruction and avoids unnecessary math/jargon. |
| AC-08 | Verified | `DualTrackRouter` persists `scientific_router` and `general_router` separately (`test_ac08_ac09_ac10_...`). |
| AC-09 | Verified | Wraps preserved `LoadBearingRouter` (`legacy_router.py`) with 3 arms (`SYMBOLIC`, `HYBRID`, `LLM_CREATIVE`). |
| AC-10 | Verified | Safety, evidence, and deterministic computation overrides execute before Thompson Sampling. |
| AC-11 | Verified | `LAYER1_STORE` raises `Layer1ImmutabilityError` on any add/update/delete/promote attempt; 14-theorem SHA-256 verified. |
| AC-12 | Verified | Untouched 9-step `SnapshotEngine` (`wardenclyffe/core/engine.py`) passes 100-step Kepler regression test. |
| AC-13 | Verified | `EpistemicClockHeuristic` & 14.23-bit heuristic carry explicit computational scheduling disclaimers. |
| AC-14 | Verified | `groundedness_verifier.py` produces separate `groundedness_G` and `verification_V` independent of user ratings. |
| AC-15 | Verified | `feedback_manager.py` captures optional 1–5 `O/A/U`, preserves `None` (`NULL`), and marks `Q` provisional when missing. |
| AC-16 | Verified | `KnowledgeCurationManager` enforces `Q > 0.95` as nomination only before domain hard gates. |
| AC-17 | Verified | Generalised candidates auto-promote to `GENERAL_VERIFIED` only after `Q > 0.95`, provenance, dedup, conflict, and G/V gates pass. |
| AC-18 | Verified | Scientific candidates enter `SCIENTIFIC_PENDING_VERIFICATION` and move to `SCIENTIFIC_VERIFIED` only via `verify_pending_scientific_fact`. |
| AC-19 | Verified | `attempt_layer1_write` fails loudly and logs `LAYER1_WRITE_BLOCKED`. |
| AC-20 | Verified | `ScientificMemoryStore` and `GeneralisedMemoryStore` are strictly isolated with scoped `MIXED` retrieval. |
| AC-21 | Verified | `MemoryIsolationError` blocks cross-track writes; Feynman level and equations carry over on scientific follow-ups. |
| AC-22 | Verified | Versioned promotions, rollbacks (`rollback_promotion`), and PII-redacted `AuditLogger` verified. |
| AC-23 | Verified | `SessionKG` (4 epistemic states), `NOUSReasoner` gaps, abduction, bisociative analogies, and neural predicates pass regression. |
| AC-24 | Verified | 9/9 `test_v21_suite.py` tests and 7/7 `run_evaluation_corpus.py` queries passed with 14-theorem integrity intact. |

---

## 2. Operator Runbook & Rollback Switches

### Running Locally
```bash
cp .env.example .env
# Set your live GEMINI_API_KEY in .env
pip install -r requirements.txt
python -X utf8 app.py
# Open http://127.0.0.1:5070
```

### Rollback Controls
- **Model Rollback:** Set `USE_HYDROGEN_ADAPTER=false` (or call `orchestrator.hydrogen.set_rollback(True)`) to revert `active_model_id` to `ROLLBACK_MODEL_ID` (`gemini-2.5-flash`).
- **Dual-Router Rollback:** Set `ENABLE_DUAL_ROUTING=false` to fall back to the legacy shared shadow router.
- **Knowledge Promotion Rollback:** Call `POST /api/knowledge/rollback` with `{"fact_id": "...", "reason": "..."}` or set `orchestrator.curation.writes_enabled = False`.

### Known Limitations
- Live `gemini-4-hydrogen` network verification was not run against Google's endpoint because the prior workspace API key returned `403 PERMISSION_DENIED (leaked)`. Without a valid `GEMINI_API_KEY`, the app operates in deterministic symbolic + offline fallback mode.

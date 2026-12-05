# ARCHITECTURE AUDIT — Wardenclyffe / NOUS v2.0 Baseline -> v2.1

**Phase:** 0 (Repository Audit & Baseline Capture)  
**Date:** 2026-12-05  
**Target Release:** Wardenclyffe NOUS v2.1 (`wardenclyffe_nous_v2_1`)  
**Audited Repositories:**
- `c:/Users/chinm/OneDrive/projects/wardenclyffe` (remote: `nous_chatbotv2.git`, commit `ef19cce`)
- `c:/Users/chinm/OneDrive/projects/nous_chatbot` (remote: `nous_chatbot.git`, commit `8293e35`)

---

## 1. Phase 0 Audit Checklist (PRD Section 15.2)

| Audit Target | Existing Baseline Findings | Gap vs. PRD v1.1 |
|---|---|---|
| **Entrypoints & Runtime Surface** | `wardenclyffe_chat/app.py` (Flask, port 5060), `nous_chatbot/app.py` (Flask, port 5050), `api/index.py`, `vercel.json`. Python `3.13.7`, `flask 3.1.3`, `numpy 2.4.1`, `requests 2.32.5`, deprecated `google-generativeai 0.8.6`. | `google-genai >= 2.34.0` installed (`3.7.0`) for v2.1; legacy `app.py` files load `.env` and hardcode a fallback API key. |
| **physics_symbolic_adapter (Layer 1 + 9-Step Core)** | `wardenclyffe/core/engine.py` (`SnapshotEngine`: 9-step Verlet + projection + 14.23-bit subdivision); `wardenclyffe_chat/symbolic_engine.py` (`SYMBOLIC_FACTS` has exactly **14** theorem records + 7 deterministic calculators); `nous_chatbot/nous_brain.py` (`SessionKG`, `NOUSReasoner` abduction, gaps, bisociative analogies). | Theorems sit in a mutable Python `dict` (`SYMBOLIC_FACTS`) with no runtime write-lock or checksum; `wardenclyffe_chat` and `nous_chatbot` are split across two repos (`SessionKG`/abduction/bisociation not wired into `wardenclyffe_chat`). |
| **Epistemic Clock Coupling** | `wardenclyffe_chat/app.py` (`EpistemicClock`) and `nous_chatbot/nous_brain.py` (`EpistemicEngine`) compute `E_n = base + L_n + C_n`, `dt = pi*h/(2*E_n)` or `h/E_n`, `eta_n = gamma*h/E_n`. `nous_llm.py` maps `inference_mode` directly to `temperature` (`0.10..0.90`). | `nous_brain.py` used `h/E_n` instead of `pi*h/(2*E_n)`; temperature tuning is incompatible with `gemini-4-hydrogen`; heuristics need explicit Scientific Integrity disclaimers (AC-13). |
| **dual_track_router (Existing TS Bandit)** | `wardenclyffe_chat/router.py` (`LoadBearingRouter`) has 3 arms (`SYMBOLIC`, `HYBRID`, `LLM_CREATIVE`), Beta posteriors (`alpha`, `beta`), physics bias, `symbolic_score > 0.6` safety override, persisted in `router_state.json`. | Single shared bandit mixes scientific and generalised reward histories; `compute_groundedness` is a simple keyword/tag heuristic and does not enforce independent verification `V`. |
| **hydrogen_model_adapter (Current LLM Client)** | `wardenclyffe_chat/app.py` uses `google.generativeai` (`gemini-2.5-flash`) with `temperature=0.3`/`0.7`. `nous_chatbot/nous_llm.py` uses `google.generativeai` (`gemini-3.5-flash`) with `temperature=0.1..0.9`. | Uses deprecated `google-generativeai`; hardcoded fallback API key returns `403 PERMISSION_DENIED (leaked)`; no `thinking_level`, no `thought_signature` round-tripping, no continuation support. |
| **conversation_manager & Dual Memory** | Both `app.py` files use a single global `_history = []` list; `nous_chatbot` has a single `SessionKG` with 4 epistemic states (`KNOWN_TRUE`, `HYPOTHESISED`, `CONJECTURED`, `UNKNOWN`). | No domain classifier, no Scientific vs. Generalised memory isolation, no MIXED subquestion decomposition, no Feynman L1-L4 persistence across mode handoffs. |
| **groundedness_verifier & knowledge_promotion** | `symbolic_engine.ground_check()` + `router.compute_groundedness()` only check tag overlap and 3 hardcoded wrong formulas (`hbar/e`, etc.). | No separate `G` and `V` evaluators, no optional `O/A/U` feedback ledger, no `Q` formula, no atomic claim extraction, no semantic dedup, no Layer 2 promotion gates, no audit log. |
| **Tests, Benchmarks & Observability** | `wardenclyffe/examples/demo_kepler.py`, `demo_collision.py`, `demo_llm.py` exist as manual scripts; no `pytest` / `unittest` suite or audit logger exists. | Full automated test suite, 5-part Evaluation Corpus, structured trace/audit logging, and rollback toggles required for v2.1. |

---

## 2. Module-to-File Map (Section 4.6 -> Wardenclyffe NOUS v2.1)

| PRD Logical Module | Existing Baseline Source | Wardenclyffe NOUS v2.1 Module |
|---|---|---|
| `domain_classifier` | *(new)* | `nous_v21/domain_classifier.py` |
| `conversation_manager` / `handoff_manager` | `wardenclyffe_chat/app.py` (`_history`) | `nous_v21/conversation_manager.py` & `nous_v21/memory_stores.py` |
| `dual_track_router` | `wardenclyffe_chat/router.py` | `nous_v21/legacy_router.py` (preserved) wrapped by `nous_v21/dual_track_router.py` |
| `physics_symbolic_adapter` | `wardenclyffe/core/*`, `wardenclyffe/llm/interface.py`, `wardenclyffe_chat/symbolic_engine.py`, `nous_chatbot/nous_brain.py` | `wardenclyffe/*` (untouched), `nous_v21/layer1_theorems.py` (write-locked), `nous_v21/session_kg.py`, `nous_v21/physics_symbolic_adapter.py` |
| `hydrogen_model_adapter` | `nous_chatbot/nous_llm.py`, `wardenclyffe_chat/app.py` | `nous_v21/hydrogen_model_adapter.py` |
| `response_policy` | `wardenclyffe_chat/app.py` prompts | `nous_v21/response_policy.py` |
| `groundedness_verifier` | `symbolic_engine.ground_check`, `router.compute_groundedness` | `nous_v21/groundedness_verifier.py` |
| `feedback_manager` | *(new)* | `nous_v21/feedback_manager.py` |
| `knowledge_promotion` / `knowledge_verifier` | *(new; orthogonal to `SessionKG`)* | `nous_v21/knowledge_promotion.py` |
| `audit_logger` | *(new)* | `nous_v21/audit_logger.py` |

---

## 3. Baseline Test & Metrics Report

1. **9-Step Snapshot Engine (`wardenclyffe/examples/demo_kepler.py`):**
   - Initial Energy: `-0.000500`
   - 1000 snapshots: `dt min=0.50000, max=0.50000, mean=0.50000`, `xi mean=0.00249`, `Final Energy Violation: 9.98e-04`
2. **Collision Demo (`wardenclyffe/examples/demo_collision.py`):**
   - `Momentum Violation: 2.23e-05`, `Energy Violation: 4.73e+00`
3. **LLM Tool Demo (`wardenclyffe/examples/demo_llm.py`):**
   - `create_scene(kepler)` -> `simulate(50)` -> `explain()` succeeded (`t=25.000`, `50` snapshots).
4. **14 Protected Theorems (`wardenclyffe_chat/symbolic_engine.py`):**
   - Count verified = **14**: `ML_BOUND`, `MT_BOUND`, `DIMENSIONLESS_ACTION`, `SNAPSHOT_GAUGE`, `INFO_BOUND`, `BREMERMANN_RECOVERY`, `RAD_SCALING`, `MAT_SCALING`, `DE_SCALING`, `HOLOGRAPHIC_CONNECTION`, `LANDAUER_TICK`, `MIN_DISSIPATION_CLOCK`, `COMPUTE_BOUND`, `AI_BOUND_IRRELEVANCE`.
5. **Flask Baseline (`wardenclyffe_chat/app.py` via `test_client`):**
   - `GET /` -> `200`
   - `POST /api/chat` (`"What is the Margolus-Levitin bound?"`) -> `200`, `route=HYBRID` (fell back to symbolic because remote LLM returned HTTP 403).
6. **NOUS v2.0 Brain (`nous_chatbot/nous_brain.py`):**
   - `SessionKG` + `EpistemicEngine` + `NOUSReasoner` ran cleanly offline (`inference_mode=DEEP_ANALOGY`, `Gaps=2`, `Hyp=1`).
7. **Live Gemini API Check (`google-genai 3.7.0`):**
   - Existing hardcoded key failed with `403 PERMISSION_DENIED: Your API key was reported as leaked.`

---

## 4. Risk & Discrepancy Register

1. **Leaked Hardcoded API Key (Critical Security Risk):** Both v2.0 repos hardcode an exposed `GEMINI_API_KEY` in Python source and `.env` files. **Mitigation in v2.1:** Remove all hardcoded keys, read `GEMINI_API_KEY` solely from runtime environment / `.env` (gitignored), provide `.env.example`, and implement clean offline/symbolic fallback when no valid key is configured.
2. **Split Codebase Discrepancy:** `SessionKG`, DeepProbLog predicate emulation, abduction, and bisociative analogies live in `nous_chatbot`, whereas the 9-step `SnapshotEngine`, 14 theorems, and Thompson Sampling `LoadBearingRouter` live in `wardenclyffe`. **Mitigation in v2.1:** Unify both baseline assets cleanly behind `physics_symbolic_adapter` and `session_kg` without rewriting either core.
3. **Kepler `dt_max` Clamping vs. `xi >= pi/2`:** In `wardenclyffe/worlds/scene.py`, `dt_max=0.5` clamps `snapshot_duration` when `e_eff` is small (`0.005`), yielding `xi < pi/2` in `demo_kepler.py`. Documented as observed baseline behavior; 9-step `SnapshotEngine` order is preserved intact.
4. **Deprecated SDK (`google-generativeai` -> `google-genai 3.7.0`):** Upgraded to `google-genai >= 2.34.0` (`3.7.0`) supporting `ThinkingLevel` (`LOW`, `MEDIUM`, `HIGH`, `XHIGH`) and `interactions` continuation, while stripping unsupported `temperature`/`top_p`/`top_k`/`thinking_budget`/`MINIMAL`.

---

## 5. Phase 1–5 Execution Sequence
- **Phase 1:** `hydrogen_model_adapter.py` (`gemini-4-hydrogen`, `thinking_level`, `thought_signature` preservation, continuation, rollback flag).
- **Phase 2:** `domain_classifier.py`, `epistemic_clock.py`, `dual_track_router.py` (isolated `scientific_router` and `general_router`, shadow mode, overrides).
- **Phase 3:** `response_policy.py` (Feynman L1-L4 default L2; Plain English), `memory_stores.py`, `conversation_manager.py` (MIXED consistency merger & seamless handoffs).
- **Phase 4:** `groundedness_verifier.py` (`G` & `V`), `feedback_manager.py` (`O/A/U`, provisional `Q`, isolated rewards), `knowledge_promotion.py` (Layer 1 write-lock, Layer 2A/2B gated promotion, dedup/conflict, rollback), `audit_logger.py`.
- **Phase 5:** Unified Flask server (`app.py`, `api/index.py`, `vercel.json`), Wardenclyffe NOUS v2.1 Web UI (`templates/index.html`), full regression + AC-01..AC-24 + 5-part Evaluation Corpus test suite, `RELEASE_REPORT.md`, and `OPERATOR_RUNBOOK.md`.

"""
test_v21_suite.py — Comprehensive Acceptance & Regression Test Suite (AC-01..AC-24)
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app
from wardenclyffe.worlds.scene import create_kepler_scene
from nous_v21.audit_logger import AuditLogger
from nous_v21.conversation_manager import WardenclyffeOrchestrator
from nous_v21.domain_classifier import classify_request
from nous_v21.dual_track_router import DualTrackRouter
from nous_v21.epistemic_clock import EpistemicClockHeuristic
from nous_v21.feedback_manager import FeedbackManager
from nous_v21.groundedness_verifier import verify_response
from nous_v21.hydrogen_model_adapter import (
    HYDROGEN_MODEL_ID,
    HydrogenModelAdapter,
    select_thinking_level,
)
from nous_v21.knowledge_promotion import (
    FactCandidate,
    KnowledgeCurationManager,
    VerificationLifecycle,
)
from nous_v21.layer1_theorems import (
    EXPECTED_THEOREM_COUNT,
    LAYER1_STORE,
    Layer1ImmutabilityError,
    SYMBOLIC_FACTS,
)
from nous_v21.legacy_router import ROUTE_HYBRID, ROUTE_LLM, ROUTE_SYMBOLIC
from nous_v21.memory_stores import (
    GeneralisedMemoryStore,
    MemoryIsolationError,
    ScientificMemoryStore,
)
from nous_v21.session_kg import Anomaly, KGNode, NOUSReasoner, SessionKG, Triple


class _MockHydrogenClient:
    """Simulates google-genai client for multi-turn tool calls, thought_signatures, and MAX_TOKENS continuation."""
    is_mock = True

    def __init__(self):
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        turn_idx = len(self.calls)
        if turn_idx == 1:
            # First turn triggers tool call + thought_signature
            part = SimpleNamespace(thought_signature=b"sig_turn_1_abc")
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
            fc = SimpleNamespace(name="calc_ml", args={"energy": 1.0})
            return SimpleNamespace(
                candidates=[cand],
                function_calls=[fc],
                text="",
                usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=10, thoughts_token_count=25),
            )
        if turn_idx == 2:
            # Second turn hits MAX_TOKENS with thought_signature
            part = SimpleNamespace(thought_signature=b"sig_turn_2_def")
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="MAX_TOKENS")
            return SimpleNamespace(
                candidates=[cand],
                function_calls=[],
                text="Segment 1 of physical derivation.",
                usage_metadata=SimpleNamespace(prompt_token_count=60, candidates_token_count=30, thoughts_token_count=40),
            )
        part = SimpleNamespace(thought_signature=b"sig_turn_3_ghi")
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
        return SimpleNamespace(
            candidates=[cand],
            function_calls=[],
            text="Segment 2 completing derivation.",
            usage_metadata=SimpleNamespace(prompt_token_count=70, candidates_token_count=20, thoughts_token_count=15),
        )


class TestWardenclyffeNousV21(unittest.TestCase):

    # ── Phase 1: AC-01, AC-02 ──────────────────────────────────────────────
    def test_ac01_ac02_hydrogen_adapter_params_signatures_continuation_rollback(self):
        mock_client = _MockHydrogenClient()
        adapter = HydrogenModelAdapter(api_key="test-key", client=mock_client)
        self.assertEqual(adapter.active_model_id, HYDROGEN_MODEL_ID)

        resp = adapter.generate(
            prompt="Derive Margolus-Levitin bound",
            system_instruction="Be concise",
            thinking_level="XHIGH",
            tool_executor=lambda name, args: {"dt": 1.65e-34},
            extra_params={
                "temperature": 0.9,
                "top_p": 0.95,
                "top_k": 40,
                "thinking_budget": 1024,
                "frequency_penalty": 0.5,
                "presence_penalty": 0.5,
                "candidate_count": 3,
            },
        )
        self.assertFalse(resp.fallback_used)
        self.assertEqual(resp.model_id, "gemini-4-hydrogen")
        self.assertEqual(resp.thinking_level, "XHIGH")
        self.assertEqual(resp.continuations, 2)
        self.assertEqual(resp.thought_signatures, [b"sig_turn_1_abc", b"sig_turn_2_def", b"sig_turn_3_ghi"])
        self.assertIn("Segment 1", resp.text)
        self.assertIn("Segment 2", resp.text)

        # Verify unsupported params were stripped from config sent to SDK
        sent_cfg = mock_client.calls[0]["config"]
        for bad_key in ("temperature", "top_p", "top_k", "thinking_budget", "frequency_penalty", "presence_penalty"):
            self.assertNotIn(bad_key, sent_cfg)
        self.assertEqual(sent_cfg["candidate_count"], 1)
        self.assertEqual(sent_cfg["thinking_config"]["thinking_level"], "XHIGH")

        # MINIMAL must be rejected
        with self.assertRaises(ValueError):
            select_thinking_level("SCIENTIFIC", "routine", explicit_level="MINIMAL")
        with self.assertRaises(ValueError):
            adapter.build_generate_config("sys", thinking_level="MINIMAL")

        # Instant rollback toggle
        adapter.set_rollback(True)
        self.assertEqual(adapter.active_model_id, "gemini-2.5-flash")
        adapter.set_rollback(False)
        self.assertEqual(adapter.active_model_id, "gemini-4-hydrogen")

    # ── Phase 2: AC-03, AC-04, AC-05, AC-08, AC-09, AC-10 ─────────────────
    def test_ac03_ac04_ac05_domain_classifier_and_mixed_decomposition(self):
        c_sci = classify_request("What is the Margolus-Levitin bound?")
        self.assertEqual(c_sci.domain, "SCIENTIFIC")
        self.assertTrue(c_sci.requires_symbolic_computation)

        # Number alone must NOT make a query SCIENTIFIC
        c_gen = classify_request("Draft 3 bullet points for tomorrow's meeting follow-up email")
        self.assertEqual(c_gen.domain, "GENERALISED")
        self.assertFalse(c_gen.requires_symbolic_computation)

        c_mix = classify_request("Compare the physics of battery energy density with the market implications")
        self.assertEqual(c_mix.domain, "MIXED")
        self.assertEqual(len(c_mix.decomposition), 2)
        self.assertEqual({s.domain for s in c_mix.decomposition}, {"SCIENTIFIC", "GENERALISED"})

        c_unc = classify_request("Explain the bound")
        self.assertEqual(c_unc.domain, "UNCERTAIN")
        self.assertIsNotNone(c_unc.clarification_question)

    def test_ac08_ac09_ac10_dual_router_isolation_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = DualTrackRouter(
                sci_state_file=os.path.join(tmp, "sci.json"),
                gen_state_file=os.path.join(tmp, "gen.json"),
            )
            gen_before = router.general_router.get_stats()
            router.update_reward("SCIENTIFIC", ROUTE_SYMBOLIC, 0.99)
            gen_after = router.general_router.get_stats()
            # Generalised router MUST be completely untouched by scientific reward
            self.assertEqual(gen_before, gen_after)

            sci_before = router.scientific_router.get_stats()
            router.update_reward("GENERALISED", ROUTE_LLM, 0.95)
            sci_after = router.scientific_router.get_stats()
            # Scientific router MUST be completely untouched by generalised reward
            self.assertEqual(sci_before, sci_after)

            # Deterministic override must select SYMBOLIC regardless of LLM prior
            dec = router.route_request(
                query="Compute the Margolus-Levitin bound for 1.5 J",
                track="SCIENTIFIC",
                complexity="routine",
                requires_symbolic_computation=True,
                requires_external_evidence=False,
                has_symbolic_coverage=True,
            )
            self.assertEqual(dec.arm, ROUTE_SYMBOLIC)
            self.assertEqual(dec.override_applied, "DETERMINISTIC_SYMBOLIC_OVERRIDE")

    # ── Phase 3: AC-06, AC-07, AC-13, AC-20, AC-21 ────────────────────────
    def test_ac20_ac21_memory_isolation_and_handoff_continuity(self):
        sci_mem = ScientificMemoryStore()
        gen_mem = GeneralisedMemoryStore()

        with self.assertRaises(MemoryIsolationError):
            sci_mem.record_turn("req1", "user", "Draft an email", track="GENERALISED")
        with self.assertRaises(MemoryIsolationError):
            gen_mem.record_turn("req2", "assistant", "Δt ≥ πℏ/(2E)", track="GENERALISED", contains_scientific_fact=True)

        orch = WardenclyffeOrchestrator()
        r1 = orch.handle_request("Explain the Margolus-Levitin bound", requested_feynman_level=3)
        self.assertEqual(r1["classification"]["domain"], "SCIENTIFIC")
        self.assertEqual(r1["feynman_level"], 3)
        self.assertIn("Derivation", r1["summary"])

        # Follow-up carries Feynman level 3 and scientific track
        r2 = orch.handle_request("What happens if we check Level 1 intuitively?")
        self.assertEqual(r2["classification"]["domain"], "SCIENTIFIC")
        self.assertEqual(r2["feynman_level"], 1)

        # Switch to Generalised: Scientific memory must NOT leak into Generalised store
        r3 = orch.handle_request("Draft a short follow-up email for our team meeting")
        self.assertEqual(r3["classification"]["domain"], "GENERALISED")
        self.assertEqual(len(orch.gen_memory.turns), 2)
        self.assertEqual(len(orch.sci_memory.turns), 4)

    def test_ac13_epistemic_clock_heuristic_disclaimer(self):
        clock = EpistemicClockHeuristic()
        state = clock.evaluate("Derive Margolus-Levitin bound", ROUTE_SYMBOLIC, 0.95, domain="SCIENTIFIC")
        self.assertIn("not an established physical bound on LLM cognition", state["heuristic_disclaimer"])
        self.assertIn(state["recommended_thinking_level"], ("HIGH", "XHIGH"))

    # ── Phase 4: AC-11, AC-14..AC-19, AC-22 ───────────────────────────────
    def test_ac11_ac19_layer1_write_lock_and_14_theorems(self):
        integrity = LAYER1_STORE.verify_integrity()
        self.assertEqual(integrity["count"], EXPECTED_THEOREM_COUNT)
        self.assertTrue(integrity["intact"])

        with self.assertRaises(Layer1ImmutabilityError):
            LAYER1_STORE.add_theorem("NEW_LAW", {})
        with self.assertRaises(Layer1ImmutabilityError):
            LAYER1_STORE.update_theorem("ML_BOUND", {})
        with self.assertRaises(Layer1ImmutabilityError):
            LAYER1_STORE.delete_theorem("ML_BOUND")
        with self.assertRaises(Layer1ImmutabilityError):
            LAYER1_STORE.promote_to_layer1("NEW_LAW")

        audit = AuditLogger()
        curation = KnowledgeCurationManager(audit)
        with self.assertRaises(Layer1ImmutabilityError):
            curation.attempt_layer1_write("NEW_LAW")
        self.assertEqual(audit.list_events()[-1]["event_type"], "LAYER1_WRITE_BLOCKED")
        self.assertTrue(LAYER1_STORE.verify_integrity()["intact"])

    def test_ac14_to_ac18_ac22_feedback_and_gated_knowledge_promotion(self):
        router = DualTrackRouter()
        fb = FeedbackManager(router)
        audit = AuditLogger()
        curation = KnowledgeCurationManager(audit)

        # Missing ratings remain NULL and Q stays provisional
        qr = fb.register_response("resp_1", "req_1", "sess_1", "SCIENTIFIC", "SCIENTIFIC", ROUTE_SYMBOLIC, "SCIENTIFIC_SYMBOLIC", "gemini-4-hydrogen", G=0.98, V=0.99)
        self.assertIsNone(qr.O)
        self.assertIsNone(qr.A)
        self.assertIsNone(qr.U)
        self.assertTrue(qr.is_provisional)
        self.assertIsNone(qr.Q_final)

        # Provide all 3 ratings = 5 -> Q_final > 0.95
        qr_done = fb.record_feedback("resp_1", originality=5, articulation=5, perceived_accuracy=5)
        self.assertFalse(qr_done.is_provisional)
        self.assertGreater(qr_done.Q_final, 0.95)

        # Generalised candidate with Q > 0.95 auto-promotes to GENERAL_VERIFIED
        gen_cand = FactCandidate(
            statement="Quarterly supplier reviews reduce single-source lead-time variance across regional warehouses.",
            domain="GENERALISED",
            source_span="Quarterly supplier reviews...",
            source_references=["ops_review_2026"],
        )
        res_gen = curation.process_candidate(
            gen_cand,
            quality_score=0.97,
            is_provisional_q=False,
            groundedness_G=0.96,
            verification_V=0.95,
            source_response_id="resp_1",
            source_conversation_id="sess_1",
            feedback_snapshot={"O": 5, "A": 5, "U": 5},
        )
        self.assertEqual(res_gen["status"], VerificationLifecycle.GENERAL_VERIFIED.value)

        # Scientific candidate with Q > 0.95 enters SCIENTIFIC_PENDING_VERIFICATION ONLY
        sci_cand = FactCandidate(
            statement="At 300 Kelvin, erasing one bit of information dissipates at least k_B * 300 * ln(2) joules of heat.",
            domain="SCIENTIFIC",
            source_span="At 300 Kelvin...",
            units=["kelvin", "joules"],
            source_references=["LANDAUER_TICK"],
            derivation_trace="Landauer 300K check",
        )
        res_sci = curation.process_candidate(
            sci_cand,
            quality_score=0.98,
            is_provisional_q=False,
            groundedness_G=0.98,
            verification_V=0.98,
            source_response_id="resp_1",
            source_conversation_id="sess_1",
            feedback_snapshot={"O": 5, "A": 5, "U": 5},
        )
        self.assertEqual(res_sci["status"], VerificationLifecycle.SCIENTIFIC_PENDING_VERIFICATION.value)
        sci_fid = res_sci["fact"]["fact_id"]
        self.assertEqual(len(curation.scientific_verified), 0)

        # Independent verification promotes it to SCIENTIFIC_VERIFIED
        verified = curation.verify_pending_scientific_fact(sci_fid, verifier_id="unit_verifier_v1", passed=True)
        self.assertEqual(verified["lifecycle_status"], VerificationLifecycle.SCIENTIFIC_VERIFIED.value)
        self.assertEqual(len(curation.scientific_verified), 1)

        # Reversible rollback works & logs audit event
        rolled = curation.rollback_promotion(sci_fid, reason="Regression test rollback")
        self.assertEqual(rolled["lifecycle_status"], VerificationLifecycle.SUPERSEDED.value)
        self.assertEqual(len(curation.scientific_verified), 0)
        self.assertTrue(any(e["event_type"] == "PROMOTION_ROLLED_BACK" for e in audit.list_events()))

        # PII redaction in AuditLogger
        ev = audit.log("PII_TEST", {"msg": "Contact user@example.com or AIzaSyFakeKey12345678901234567890"})
        self.assertNotIn("user@example.com", ev.payload["msg"])
        self.assertNotIn("AIzaSy", ev.payload["msg"])

    # ── Phase 5: AC-12, AC-23 & Flask API Integration ─────────────────────
    def test_ac12_ac23_snapshot_engine_and_session_kg_regression(self):
        scene = create_kepler_scene()
        engine = scene.build_engine()
        engine.run(n_steps=100)
        tel = engine.get_telemetry()
        self.assertEqual(len(tel), 100)
        self.assertLess(tel[-1]["energy_violation"], 1e-2)

        kg = SessionKG()
        kg.add_node(KGNode("N1", "Concept", "Snapshot"))
        kg.add_anomaly(Anomaly("a1", "Unexpected energy drift in toy regime", "physics"))
        kg.add_triple(Triple("N1", "RELATES_TO", "Energy", epistemic="HYPOTHESISED"))
        reasoner = NOUSReasoner()
        gaps = reasoner.detect_gaps(kg)
        hyps = reasoner.abduct_hypotheses(kg, "energy drift")
        analogies = reasoner.find_analogies("kepler orbit conservation", {"bisociation_active": True, "inference_mode": "BISOCIATION"})
        self.assertGreaterEqual(len(gaps), 1)
        self.assertEqual(len(hyps), 1)
        self.assertGreaterEqual(len(analogies), 1)
        self.assertGreater(reasoner.evaluate_neural_predicate("anomaly_novelty", ["unexpected paradox"]), 0.5)

    def test_flask_end_to_end_routes(self):
        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        facts_res = client.get("/api/facts").get_json()
        self.assertEqual(facts_res["integrity"]["count"], 14)

        chat_res = client.post("/api/chat", json={"message": "Compute the Margolus-Levitin bound for 2.5 J", "feynman_level": 2})
        self.assertEqual(chat_res.status_code, 200)
        data = chat_res.get_json()
        self.assertEqual(data["classification"]["domain"], "SCIENTIFIC")
        self.assertEqual(data["policy_path"], "SCIENTIFIC_SYMBOLIC")
        self.assertGreater(data["verification"]["groundedness_G"], 0.9)

        fb_res = client.post("/api/feedback", json={"response_id": data["response_id"], "originality": 5, "articulation": 4})
        self.assertEqual(fb_res.status_code, 200)
        fb_json = fb_res.get_json()
        self.assertTrue(fb_json["quality"]["is_provisional"])
        self.assertIsNone(fb_json["quality"]["U"])

        sim_res = client.post("/api/simulate", json={"preset": "kepler", "n_steps": 25})
        self.assertEqual(sim_res.status_code, 200)
        self.assertEqual(sim_res.get_json()["snapshots"], 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)

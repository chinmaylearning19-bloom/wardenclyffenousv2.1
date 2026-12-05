"""
test_v21_suite.py — Automated Tests for Simplified Wardenclyffe NOUS v2.1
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
from nous_v21.domain_classifier import classify_request
from nous_v21.dual_track_router import DualTrackRouter
from nous_v21.hydrogen_model_adapter import (
    HYDROGEN_MODEL_ID,
    HydrogenModelAdapter,
    select_thinking_level,
)
from nous_v21.legacy_router import ROUTE_LLM, ROUTE_SYMBOLIC
from nous_v21.memory_stores import (
    GeneralisedMemoryStore,
    MemoryIsolationError,
    ScientificMemoryStore,
)
from nous_v21.orchestrator import WardenclyffeOrchestrator
from nous_v21.symbolic_facts import SYMBOLIC_FACTS


class _MockHydrogenClient:
    is_mock = True

    def __init__(self):
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        part = SimpleNamespace(thought_signature=b"sig_mock_1")
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
        return SimpleNamespace(
            candidates=[cand],
            function_calls=[],
            text="Mocked Gemini 4 Hydrogen response.",
            usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=12, thoughts_token_count=8),
        )


class TestSimplifiedNousV21(unittest.TestCase):

    def test_hydrogen_adapter_config_and_mock_generation(self):
        mock_client = _MockHydrogenClient()
        adapter = HydrogenModelAdapter(api_key="test-key", client=mock_client)
        self.assertEqual(adapter.active_model_id, HYDROGEN_MODEL_ID)

        resp = adapter.generate(
            prompt="Explain phase space",
            system_instruction="Feynman Level 2",
            thinking_level="HIGH",
            extra_params={"temperature": 0.8, "top_p": 0.9, "thinking_budget": 500, "candidate_count": 2},
        )
        self.assertFalse(resp.fallback_used)
        self.assertEqual(resp.text, "Mocked Gemini 4 Hydrogen response.")
        sent_cfg = mock_client.calls[0]["config"]
        for bad in ("temperature", "top_p", "thinking_budget"):
            self.assertNotIn(bad, sent_cfg)
        self.assertEqual(sent_cfg["candidate_count"], 1)
        self.assertEqual(sent_cfg["thinking_config"]["thinking_level"], "HIGH")

        with self.assertRaises(ValueError):
            select_thinking_level("SCIENTIFIC", "routine", explicit_level="MINIMAL")

    def test_domain_classifier_and_mixed_split(self):
        self.assertEqual(classify_request("What is the Margolus-Levitin bound?").domain, "SCIENTIFIC")
        self.assertEqual(classify_request("Draft 3 bullet points for a status email").domain, "GENERALISED")
        mix = classify_request("Compare the physics of battery energy density with the market implications")
        self.assertEqual(mix.domain, "MIXED")
        self.assertEqual(len(mix.decomposition), 2)
        self.assertEqual(classify_request("Explain the bound").domain, "UNCERTAIN")

    def test_isolated_routers_and_memory_stores(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = DualTrackRouter(
                sci_state_file=os.path.join(tmp, "sci.json"),
                gen_state_file=os.path.join(tmp, "gen.json"),
            )
            gen_before = router.general_router.get_stats()
            router.update_reward("SCIENTIFIC", ROUTE_SYMBOLIC, 0.98)
            self.assertEqual(gen_before, router.general_router.get_stats())

            sci_before = router.scientific_router.get_stats()
            router.update_reward("GENERALISED", ROUTE_LLM, 0.92)
            self.assertEqual(sci_before, router.scientific_router.get_stats())

        sci_mem = ScientificMemoryStore()
        gen_mem = GeneralisedMemoryStore()
        with self.assertRaises(MemoryIsolationError):
            sci_mem.record_turn("r1", "user", "hi", track="GENERALISED")
        with self.assertRaises(MemoryIsolationError):
            gen_mem.record_turn("r2", "assistant", "Δt ≥ πℏ/(2E)", track="GENERALISED", contains_scientific_fact=True)

    def test_feynman_level_only_for_scientific_queries(self):
        orch = WardenclyffeOrchestrator(client=_MockHydrogenClient())
        sci = orch.handle_request("Explain phase space", requested_feynman_level=3)
        self.assertTrue(sci["feynman_applies"])
        self.assertEqual(sci["feynman_level"], 3)

        gen = orch.handle_request("Draft a short follow-up message")
        self.assertFalse(gen["feynman_applies"])
        self.assertIsNone(gen["feynman_level"])

    def test_14_protected_theorems_and_flask_routes(self):
        self.assertEqual(len(SYMBOLIC_FACTS), 14)
        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/api/facts").get_json()["count"], 14)

        chat_res = client.post("/api/chat", json={"message": "What is the Margolus-Levitin bound?", "feynman_level": 2})
        self.assertEqual(chat_res.status_code, 200)
        data = chat_res.get_json()
        self.assertEqual(data["classification"]["domain"], "SCIENTIFIC")
        self.assertTrue(data["feynman_applies"])
        self.assertIn("Margolus-Levitin", data["summary"])

        fb = client.post("/api/feedback", json={"response_id": data["response_id"], "perceived_accuracy": 5})
        self.assertEqual(fb.status_code, 200)
        self.assertTrue(fb.get_json()["quality"]["is_provisional"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

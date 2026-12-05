"""
run_evaluation_corpus.py — 5-Part Evaluation Corpus Runner (PRD Section 14)

Evaluates:
  1. Scientific set
  2. Generalised set
  3. Mixed set
  4. Continuity set
  5. Knowledge-corpus set
"""
from __future__ import annotations

import os
import sys
import statistics

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nous_v21.conversation_manager import WardenclyffeOrchestrator
from nous_v21.knowledge_promotion import FactCandidate
from nous_v21.layer1_theorems import LAYER1_STORE


def main():
    orch = WardenclyffeOrchestrator()

    corpus = [
        ("SCIENTIFIC", "What is the Margolus-Levitin bound?"),
        ("SCIENTIFIC", "Compute the minimum snapshot duration for 1.5e-18 J using Margolus-Levitin."),
        ("SCIENTIFIC", "Simulate the kepler orbit with the snapshot engine."),
        ("GENERALISED", "Draft 3 bullet points for a project status follow-up email."),
        ("GENERALISED", "Suggest a clear meeting agenda for a 30-minute product review."),
        ("MIXED", "Compare the physics of battery energy density with the market implications."),
        ("UNCERTAIN", "Explain the bound"),
    ]

    latencies = []
    domain_matches = 0
    for expected_domain, query in corpus:
        res = orch.handle_request(query)
        latencies.append(res["latency_ms"])
        got = res["classification"]["domain"]
        ok = got == expected_domain
        if ok:
            domain_matches += 1
        print(
            f"[{'PASS' if ok else 'FAIL'}] expected={expected_domain:11s} got={got:11s} "
            f"path={res['policy_path']:28s} G={res['verification']['groundedness_G']:.2f} "
            f"V={res['verification']['verification_V']:.2f} latency={res['latency_ms']:.2f}ms"
        )

    # Continuity check
    r_c1 = orch.handle_request("Explain the Bekenstein information bound", requested_feynman_level=3)
    r_c2 = orch.handle_request("Show Level 1 intuitively")
    continuity_ok = (r_c1["feynman_level"] == 3 and r_c2["feynman_level"] == 1)

    # Knowledge-corpus gate check
    sci_cand = FactCandidate(
        statement="Landauer erasure of 1 bit at 300 K dissipates at least k_B * 300 * ln(2) joules.",
        domain="SCIENTIFIC",
        source_span="Landauer erasure...",
        units=["kelvin", "joules"],
        source_references=["LANDAUER_TICK"],
        derivation_trace="300K evaluation",
    )
    prom = orch.curation.process_candidate(
        sci_cand,
        quality_score=0.98,
        is_provisional_q=False,
        groundedness_G=0.98,
        verification_V=0.98,
        source_response_id="eval_1",
        source_conversation_id=orch.session_id,
        feedback_snapshot={"O": 5, "A": 5, "U": 5},
    )
    knowledge_gate_ok = prom["status"] == "SCIENTIFIC_PENDING_VERIFICATION"

    p50 = statistics.median(latencies)
    p95 = max(latencies)
    print("\n--- Evaluation Summary ---")
    print(f"Classifier Accuracy : {domain_matches}/{len(corpus)} ({100*domain_matches/len(corpus):.1f}%)")
    print(f"Continuity Passed   : {continuity_ok}")
    print(f"Knowledge Gate OK   : {knowledge_gate_ok}")
    print(f"Layer 1 Intact (14) : {LAYER1_STORE.verify_integrity()['intact']}")
    print(f"Latency p50 / max   : {p50:.2f}ms / {p95:.2f}ms")


if __name__ == "__main__":
    main()

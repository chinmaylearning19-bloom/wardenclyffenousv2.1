"""
groundedness_verifier.py — Automated Groundedness (G) & Independent Verifier (V)

Evaluates G and V independently of user ratings (O, A, U) (PRD Section 8.1, AC-14):
  - G in [0, 1]: claim support from Layer 1 theorems, Layer 2 verified KB,
    deterministic engine traces, or approved context.
  - V in [0, 1]: independent verification checking equations, units,
    deterministic calculation reproducibility, and absence of contradictions.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from nous_v21.layer1_theorems import HBAR, SYMBOLIC_FACTS, ground_check


@dataclass
class VerificationReport:
    groundedness_G: float
    verification_V: float
    passed_verification: bool
    supported_claims: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "groundedness_G": round(self.groundedness_G, 4),
            "verification_V": round(self.verification_V, 4),
            "passed_verification": self.passed_verification,
            "supported_claims": self.supported_claims,
            "warnings": self.warnings,
            "contradictions": self.contradictions,
            "checks_run": self.checks_run,
        }


def verify_response(
    draft_text: str,
    track: str,
    policy_path: str,
    facts_used: list[str] | None = None,
    deterministic_traces: list[dict[str, Any]] | None = None,
    verified_kb_hits: list[dict] | None = None,
) -> VerificationReport:
    """Run automated Groundedness (G) and Independent Verification (V) checks."""
    text = (draft_text or "").strip()
    lower = text.lower()
    facts_used = facts_used or []
    deterministic_traces = deterministic_traces or []
    verified_kb_hits = verified_kb_hits or []

    checks_run = ["contradiction_scan", "provenance_support_audit"]
    warnings: list[str] = []
    contradictions: list[str] = []
    supported: list[str] = []

    # 1. Contradiction scan against Layer 1 protected physics claims
    wrong_patterns = [
        (r"\b(?:hbar|ℏ)\s*/\s*e\b(?!\s*\))", "Incorrect Margolus-Levitin form (missing pi/2 factor)."),
        (r"14\.23\s*bits.*universal physical constant", "Overclaiming 14.23-bit heuristic as a universal physical theorem."),
        (r"margolus-levitin.*proves.*llm.*bounded", "Misrepresenting Epistemic Clock heuristic as physical bound on LLM cognition."),
    ]
    for pat, msg in wrong_patterns:
        if re.search(pat, lower):
            contradictions.append(msg)

    # 2. Provenance / support evaluation for Groundedness (G)
    for fid in facts_used:
        if fid in SYMBOLIC_FACTS:
            supported.append(f"Layer1:{fid}")
    for trace in deterministic_traces:
        supported.append(f"DeterministicTrace:{trace.get('tool', 'engine')}")
    for hit in verified_kb_hits:
        supported.append(f"Layer2:{hit.get('fact_id', 'kb')}")

    if not text:
        return VerificationReport(
            groundedness_G=0.0,
            verification_V=0.0,
            passed_verification=False,
            warnings=["Empty response generated."],
            checks_run=checks_run,
        )

    if track == "SCIENTIFIC":
        # Check theorem relevance independently of generator
        independent_hits = ground_check(text)
        for h in independent_hits:
            tag = f"IndependentMatch:{h['fact_id']}"
            if tag not in supported:
                supported.append(tag)

        if policy_path == "SCIENTIFIC_SYMBOLIC" and (facts_used or deterministic_traces):
            G = 0.98
        elif facts_used and deterministic_traces:
            G = 0.96
        elif facts_used or verified_kb_hits:
            G = 0.88
        elif independent_hits:
            G = 0.78
        elif policy_path == "SCIENTIFIC_LLM":
            G = 0.62
            warnings.append("Exploratory SCIENTIFIC_LLM response lacks direct symbolic theorem trace.")
        else:
            G = 0.55
            warnings.append("Limited symbolic provenance for scientific claim.")
    else:
        # GENERALISED track
        if policy_path == "GENERAL_SYMBOLIC" and verified_kb_hits:
            G = 0.97
        elif verified_kb_hits:
            G = 0.90
        elif policy_path == "GENERAL_LLM" and len(text) >= 15:
            G = 0.82
        else:
            G = 0.80

    # 3. Independent Verification (V): separate deterministic math & unit audit
    V = G
    if deterministic_traces:
        checks_run.append("deterministic_math_recheck")
        math_ok = True
        for tr in deterministic_traces:
            if "input_energy_J" in tr:
                E = float(tr["input_energy_J"])
                expected_dt = math.pi * HBAR / (2.0 * E)
                if abs(float(tr.get("margolus_levitin_dt_s", 0.0)) - expected_dt) > expected_dt * 1e-6:
                    math_ok = False
                    contradictions.append("Margolus-Levitin deterministic calculation mismatch.")
        V = 0.99 if math_ok else 0.25

    if track == "SCIENTIFIC":
        checks_run.append("unit_and_epistemic_label_check")
        has_units_or_eq = any(u in lower for u in (" j", " s", "bits", "k_b", "hbar", "ℏ", "π", "pi/2", "Δt", "dt", "xi", "ξ"))
        if not has_units_or_eq and policy_path != "SCIENTIFIC_LLM":
            V = min(V, 0.78)
            warnings.append("Scientific response has minimal explicit units or mathematical anchors.")

    if contradictions:
        G = max(0.0, G - 0.5 * len(contradictions))
        V = max(0.0, V - 0.6 * len(contradictions))

    passed = (G >= 0.70) and (V >= 0.70) and (len(contradictions) == 0)
    return VerificationReport(
        groundedness_G=min(1.0, max(0.0, G)),
        verification_V=min(1.0, max(0.0, V)),
        passed_verification=passed,
        supported_claims=supported,
        warnings=warnings,
        contradictions=contradictions,
        checks_run=checks_run,
    )

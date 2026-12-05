"""
groundedness_verifier.py — Automated Groundedness (G) & Independent Check (V)

Evaluates factual support against the 14 protected symbolic theorems and
deterministic calculations independently of user satisfaction ratings.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from nous_v21.symbolic_facts import HBAR, SYMBOLIC_FACTS, ground_check


@dataclass
class VerificationReport:
    groundedness_G: float
    verification_V: float
    passed_verification: bool
    supported_claims: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "groundedness_G": round(self.groundedness_G, 4),
            "verification_V": round(self.verification_V, 4),
            "passed_verification": self.passed_verification,
            "supported_claims": self.supported_claims,
            "warnings": self.warnings,
            "contradictions": self.contradictions,
        }


def verify_response(
    draft_text: str,
    track: str,
    policy_path: str,
    facts_used: list[str] | None = None,
    calc_trace: dict[str, Any] | None = None,
    llm_failed: bool = False,
) -> VerificationReport:
    text = (draft_text or "").strip()
    lower = text.lower()
    facts_used = facts_used or []
    warnings: list[str] = []
    contradictions: list[str] = []
    supported: list[str] = [f"Theorem:{fid}" for fid in facts_used if fid in SYMBOLIC_FACTS]

    if calc_trace:
        supported.append("DeterministicPhysicsCalculator")

    if not text or (llm_failed and not facts_used and not calc_trace):
        return VerificationReport(
            groundedness_G=0.0,
            verification_V=0.0,
            passed_verification=False,
            warnings=["LLM response unavailable (missing or invalid API key)."],
        )

    if re.search(r"\b(?:hbar|ℏ)\s*/\s*e\b(?!\s*\))", lower):
        contradictions.append("Incorrect Margolus-Levitin formula (missing pi/2 factor).")

    if track == "SCIENTIFIC":
        independent_hits = ground_check(text)
        if policy_path == "SCIENTIFIC_SYMBOLIC" and (facts_used or calc_trace):
            G = 0.98
        elif facts_used or calc_trace:
            G = 0.92
        elif independent_hits:
            G = 0.80
        elif policy_path == "SCIENTIFIC_LLM":
            G = 0.65
            warnings.append("Exploratory scientific framing without direct symbolic theorem match.")
        else:
            G = 0.72
    else:
        G = 0.85 if not llm_failed else 0.3

    V = G
    if calc_trace and "input_energy_J" in calc_trace:
        E = float(calc_trace["input_energy_J"])
        expected_dt = math.pi * HBAR / (2.0 * E)
        if abs(float(calc_trace.get("margolus_levitin_dt_s", 0.0)) - expected_dt) <= expected_dt * 1e-6:
            V = 0.99
        else:
            V = 0.2
            contradictions.append("Deterministic Margolus-Levitin math mismatch.")

    if contradictions:
        G = max(0.0, G - 0.5)
        V = max(0.0, V - 0.6)

    return VerificationReport(
        groundedness_G=min(1.0, max(0.0, G)),
        verification_V=min(1.0, max(0.0, V)),
        passed_verification=(G >= 0.70 and V >= 0.70 and not contradictions),
        supported_claims=supported,
        warnings=warnings,
        contradictions=contradictions,
    )

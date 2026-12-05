"""
epistemic_clock.py — Epistemic Thermodynamic Clock Scheduling Heuristic (PRD Sections 3.3, 4.3)

Preserves:
  E_n   = E_base + L_n + C_n
  dt_n  = pi * h_scaled / (2 * E_n)
  eta_n = gamma_star * h_scaled / E_n

SCIENTIFIC INTEGRITY NOTE (AC-13):
  This clock is strictly an internal computational scheduling heuristic inspired
  by physical limits. It is NEVER represented as an established physical bound
  on LLM cognition, and no longer modulates LLM temperature (mapped instead to
  Hydrogen `thinking_level` and bandit plasticity).
"""
from __future__ import annotations

import math


class EpistemicClockHeuristic:
    """Internal computational scheduling heuristic decoupled from LLM temperature."""

    H_SCALED = 1e-5
    GAMMA_STAR = 0.01
    BISOCIATION_THRESHOLD = 5e-8
    ANALOGY_THRESHOLD = 2e-8
    HEURISTIC_DISCLAIMER = (
        "Computational scheduling heuristic inspired by Margolus-Levitin scaling; "
        "not an established physical bound on LLM cognition."
    )

    def __init__(self, base_energy: float = 1e-8):
        self.base_energy = base_energy
        self.total_emergent_time = 0.0
        self.current_snapshot = 0

    def evaluate(
        self,
        query: str,
        router_arm: int,
        groundedness: float,
        kg_metrics: dict | None = None,
        domain: str = "SCIENTIFIC",
    ) -> dict:
        # Epistemic surprise L_n
        arm_surprise = {0: 0.75, 1: 0.45, 2: 0.25}
        base_loss = arm_surprise.get(router_arm, 0.5) * max(0.0, 1.0 - float(groundedness))
        kg_surprise = 0.0
        if kg_metrics:
            kg_surprise = (
                kg_metrics.get("anomaly_density", 0.0) * 0.4
                + kg_metrics.get("contradiction_rate", 0.0) * 0.4
            )
        L_n = base_loss + kg_surprise

        # Query + graph topology complexity C_n
        word_count = len(query.split())
        C_n = math.log1p(word_count) * 0.3
        if kg_metrics and kg_metrics.get("path_entropy", 0.0) > 0:
            C_n += math.log1p(kg_metrics["path_entropy"]) * 0.2

        # Preserved formulation
        E_n = self.base_energy + L_n + C_n
        dt_n = math.pi * self.H_SCALED / (2.0 * E_n)
        eta_n = self.GAMMA_STAR * (self.H_SCALED / E_n)

        self.total_emergent_time += dt_n
        self.current_snapshot += 1

        if eta_n >= self.BISOCIATION_THRESHOLD:
            mode = "BISOCIATION"
        elif eta_n >= self.ANALOGY_THRESHOLD:
            mode = "DEEP_ANALOGY"
        elif E_n >= 0.8:
            mode = "CAREFUL_DEDUCTION"
        else:
            mode = "STANDARD_INFERENCE"

        # Map clock state to Hydrogen thinking_level (replaces temperature modulation)
        if domain == "GENERALISED":
            recommended_thinking_level = "LOW" if E_n < 0.6 else "MEDIUM"
        elif mode == "CAREFUL_DEDUCTION" or E_n >= 1.1:
            recommended_thinking_level = "XHIGH"
        else:
            recommended_thinking_level = "HIGH"

        return {
            "epistemic_energy": round(E_n, 10),
            "inference_granularity": round(dt_n, 10),
            "conceptual_plasticity": round(eta_n, 12),
            "cosmological_age": round(self.total_emergent_time, 8),
            "snapshot": self.current_snapshot,
            "inference_mode": mode,
            "bisociation_active": eta_n >= self.BISOCIATION_THRESHOLD,
            "recommended_thinking_level": recommended_thinking_level,
            "L_n": round(L_n, 6),
            "C_n": round(C_n, 6),
            "heuristic_disclaimer": self.HEURISTIC_DISCLAIMER,
        }

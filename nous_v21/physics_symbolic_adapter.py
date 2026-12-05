"""
physics_symbolic_adapter.py — Stable Adapter Over Preserved Deterministic Core

Wraps:
  1. Layer 1 Immutable Core (14 theorems + deterministic calculators, READ-ONLY)
  2. Wardenclyffe 9-Step Snapshot Engine (`wardenclyffe.core.engine.SnapshotEngine`)
  3. SessionKG + NOUSReasoner (DeepProbLog rules, abduction, bisociative analogies)
"""
from __future__ import annotations

import math
import re
from typing import Any

from wardenclyffe.llm.interface import WardenclyffeLLM
from nous_v21.layer1_theorems import (
    HBAR,
    LAYER1_STORE,
    SYMBOLIC_FACTS,
    bremermann_rate,
    dimensionless_action,
    ground_check,
    info_per_snapshot,
    landauer_entropy_rate,
    margolus_levitin_dt,
)
from nous_v21.session_kg import NOUSReasoner, SessionKG


class PhysicsSymbolicAdapter:
    """Deterministic symbolic & physics engine adapter (Layer 1 strictly read-only)."""

    def __init__(self):
        self.sim_interface = WardenclyffeLLM()
        self.reasoner = NOUSReasoner()

    def lookup_relevant_theorems(self, query: str) -> list[dict]:
        return ground_check(query)

    def run_simulation_preset(self, preset: str, n_steps: int = 50, alpha: float = 1.0) -> dict[str, Any]:
        create_res = self.sim_interface.execute_tool("create_scene", {"preset": preset, "alpha": alpha})
        if "error" in create_res:
            return create_res
        sim_res = self.sim_interface.execute_tool("simulate", {"n_steps": n_steps})
        energy_res = self.sim_interface.execute_tool("get_energy", {})
        explain_res = self.sim_interface.execute_tool("explain", {})
        telemetry = self.sim_interface.engine.get_telemetry() if self.sim_interface.engine else []
        last_tel = telemetry[-1] if telemetry else {}
        return {
            "status": "success",
            "preset": preset,
            "steps": n_steps,
            "time": sim_res.get("time", 0.0),
            "snapshots": sim_res.get("snapshots", 0),
            "per_body_energy": energy_res,
            "last_telemetry": last_tel,
            "explanation": explain_res.get("explanation", ""),
            "heuristic_note": (
                "The 14.23-bit subdivision threshold and snapshot scheduling clock are proposed "
                "design heuristics within the Wardenclyffe engine, not universal physical constants."
            ),
        }

    def execute_deterministic_calculation(self, query: str) -> dict[str, Any] | None:
        q = query.lower()
        nums = re.findall(r"[\d.]+(?:e[+-]?\d+)?", q)
        if not nums:
            return None
        try:
            val = float(nums[0])
        except ValueError:
            return None
        if val <= 0:
            return None

        if any(k in q for k in ("energy", "joule", "margolus", "bremermann", "landauer", "snapshot")):
            dt = margolus_levitin_dt(val)
            xi = dimensionless_action(val, dt)
            return {
                "input_energy_J": val,
                "margolus_levitin_dt_s": dt,
                "dimensionless_action_xi": xi,
                "xi_threshold": math.pi / 2.0,
                "info_bound_bits_heuristic": info_per_snapshot(),
                "bremermann_rate_bits_per_s": bremermann_rate(val),
                "landauer_entropy_rate_J_per_Ks": landauer_entropy_rate(val),
                "units_preserved": True,
                "reproducible": True,
            }
        return None

    def run_symbolic_scientific(
        self,
        query: str,
        session_kg: SessionKG,
        physics_telemetry: dict,
    ) -> dict[str, Any]:
        """Purely deterministic scientific execution (SCI_SYMBOLIC)."""
        q = query.lower()
        # Check if user asks to run a physics simulation preset
        for preset in ("kepler", "pendulum", "collision", "projectile", "solar_system"):
            if preset.replace("_", " ") in q or preset in q:
                if any(w in q for w in ("simulate", "run", "orbit", "trajectory", "step", "snapshot", "engine")):
                    sim_out = self.run_simulation_preset(preset=preset, n_steps=50)
                    return {
                        "mode": "SCIENTIFIC_SYMBOLIC",
                        "facts_used": ["DIMENSIONLESS_ACTION", "INFO_BOUND"],
                        "theorem_records": [SYMBOLIC_FACTS["DIMENSIONLESS_ACTION"], SYMBOLIC_FACTS["INFO_BOUND"]],
                        "calculation": None,
                        "simulation": sim_out,
                        "gaps": self.reasoner.detect_gaps(session_kg),
                        "hypotheses": self.reasoner.abduct_hypotheses(session_kg, query),
                        "analogies": self.reasoner.find_analogies(query, physics_telemetry),
                        "deterministic_traces": [{"tool": "SnapshotEngine", "preset": preset, "steps": 50}],
                        "sufficient": True,
                    }

        relevant = self.lookup_relevant_theorems(query)
        calc = self.execute_deterministic_calculation(query)
        gaps = self.reasoner.detect_gaps(session_kg)
        hyps = self.reasoner.abduct_hypotheses(session_kg, query)
        analogies = self.reasoner.find_analogies(query, physics_telemetry)

        records = [SYMBOLIC_FACTS[r["fact_id"]] for r in relevant[:3] if r["fact_id"] in SYMBOLIC_FACTS]
        traces = []
        if calc:
            traces.append({"tool": "deterministic_physics_calculator", **calc})

        return {
            "mode": "SCIENTIFIC_SYMBOLIC",
            "facts_used": [r.id for r in records],
            "theorem_records": records,
            "calculation": calc,
            "simulation": None,
            "gaps": gaps,
            "hypotheses": hyps,
            "analogies": analogies,
            "deterministic_traces": traces,
            "sufficient": bool(records or calc),
            "layer1_integrity": LAYER1_STORE.verify_integrity(),
        }

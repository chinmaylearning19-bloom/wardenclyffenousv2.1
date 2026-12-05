"""
dual_track_router.py — Isolated Dual-Track Thompson Sampling Router (PRD Section 5)

Wraps the preserved `LoadBearingRouter` into two completely independent policies:
  - `scientific_router`: retains physics-informed priors & Epistemic Clock heuristic
  - `general_router`: neutral priors, NO physics bias distortion

Hard safety, evidence, and deterministic computation overrides take precedence over
bandit exploration (AC-08, AC-09, AC-10).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from nous_v21.legacy_router import (
    LoadBearingRouter,
    QueryFeatures,
    ROUTE_HYBRID,
    ROUTE_LLM,
    ROUTE_NAMES,
    ROUTE_SYMBOLIC,
    extract_features,
)


POLICY_VERSION = "v2.1-dual-ts-1.0"

TRACK_POLICY_NAMES = {
    ("SCIENTIFIC", ROUTE_SYMBOLIC): "SCIENTIFIC_SYMBOLIC",
    ("SCIENTIFIC", ROUTE_HYBRID): "SCIENTIFIC_HYBRID",
    ("SCIENTIFIC", ROUTE_LLM): "SCIENTIFIC_LLM",
    ("GENERALISED", ROUTE_SYMBOLIC): "GENERAL_SYMBOLIC",
    ("GENERALISED", ROUTE_HYBRID): "GENERAL_HYBRID",
    ("GENERALISED", ROUTE_LLM): "GENERAL_LLM",
}


@dataclass
class RouteDecision:
    track: str  # SCIENTIFIC | GENERALISED
    arm: int
    arm_name: str
    policy_path: str
    policy_version: str
    override_applied: str | None
    posterior_snapshot: dict
    shadow_legacy_arm: str | None = None

    def to_dict(self) -> dict:
        return {
            "track": self.track,
            "arm": self.arm,
            "arm_name": self.arm_name,
            "policy_path": self.policy_path,
            "policy_version": self.policy_version,
            "override_applied": self.override_applied,
            "posterior_snapshot": self.posterior_snapshot,
            "shadow_legacy_arm": self.shadow_legacy_arm,
        }


class DualTrackRouter:
    """Manages strictly isolated scientific_router and general_router Beta posteriors."""

    def __init__(
        self,
        sci_state_file: str | None = None,
        gen_state_file: str | None = None,
        shadow_mode: bool = True,
    ):
        self.scientific_router = LoadBearingRouter(
            state_file=sci_state_file,
            priors={
                ROUTE_SYMBOLIC: (5.0, 1.0),
                ROUTE_HYBRID: (3.0, 2.0),
                ROUTE_LLM: (2.0, 3.0),
            },
            use_physics_bias=True,
        )
        self.general_router = LoadBearingRouter(
            state_file=gen_state_file,
            priors={
                ROUTE_SYMBOLIC: (2.0, 2.0),
                ROUTE_HYBRID: (3.0, 2.0),
                ROUTE_LLM: (4.0, 1.5),
            },
            use_physics_bias=False,
        )
        self._shadow_legacy_router = LoadBearingRouter(state_file=None, use_physics_bias=True) if shadow_mode else None
        self.dual_routing_enabled = os.getenv("ENABLE_DUAL_ROUTING", "true").lower() == "true"

    def route_request(
        self,
        query: str,
        track: str,
        complexity: str,
        requires_symbolic_computation: bool,
        requires_external_evidence: bool,
        epistemic_energy: float = 0.0,
        has_symbolic_coverage: bool = False,
        has_verified_general_fact: bool = False,
        is_uncertain_conservative: bool = False,
    ) -> RouteDecision:
        if track not in ("SCIENTIFIC", "GENERALISED"):
            raise ValueError(f"Router track must be SCIENTIFIC or GENERALISED, got {track!r}")

        features: QueryFeatures = extract_features(query)
        features.epistemic_energy = epistemic_energy

        router = self.scientific_router if track == "SCIENTIFIC" else self.general_router
        if not self.dual_routing_enabled and self._shadow_legacy_router is not None:
            router = self._shadow_legacy_router

        shadow_arm = None
        if self._shadow_legacy_router is not None:
            s_arm = self._shadow_legacy_router.route(features, epistemic_energy=epistemic_energy)
            shadow_arm = ROUTE_NAMES[s_arm]

        override: str | None = None
        if is_uncertain_conservative:
            arm = ROUTE_HYBRID
            override = "UNCERTAIN_CONSERVATIVE_HYBRID"
        elif track == "SCIENTIFIC":
            # Deterministic computation / theorem safety overrides bandit exploration (AC-10)
            if requires_symbolic_computation and (features.symbolic_score > 0.35 or has_symbolic_coverage):
                if complexity in ("multi_step", "derivation_research") and "explain" in query.lower():
                    arm = ROUTE_HYBRID
                    override = "DETERMINISTIC_PLUS_SYNTHESIS_HYBRID"
                else:
                    arm = ROUTE_SYMBOLIC
                    override = "DETERMINISTIC_SYMBOLIC_OVERRIDE"
            elif requires_external_evidence:
                arm = ROUTE_HYBRID
                override = "EVIDENCE_GROUNDED_HYBRID_OVERRIDE"
            elif has_symbolic_coverage and complexity == "routine":
                arm = ROUTE_SYMBOLIC
                override = "SUFFICIENT_SYMBOLIC_OVERRIDE"
            elif has_symbolic_coverage:
                arm = ROUTE_HYBRID
                override = "SYMBOLIC_GROUNDED_HYBRID"
            else:
                arm = router.route(features, epistemic_energy=epistemic_energy)
        else:
            # GENERALISED track: no physics bias distortion
            if requires_external_evidence:
                arm = ROUTE_HYBRID
                override = "GENERAL_EVIDENCE_HYBRID_OVERRIDE"
            elif has_verified_general_fact and complexity == "routine":
                arm = ROUTE_SYMBOLIC
                override = "VERIFIED_GENERAL_FACT_OVERRIDE"
            else:
                arm = router.route(features, epistemic_energy=0.0)

        return RouteDecision(
            track=track,
            arm=arm,
            arm_name=ROUTE_NAMES[arm],
            policy_path=TRACK_POLICY_NAMES[(track, arm)],
            policy_version=POLICY_VERSION,
            override_applied=override,
            posterior_snapshot=router.get_stats(),
            shadow_legacy_arm=shadow_arm,
        )

    def update_reward(self, track: str, arm: int, reward: float, metadata: dict | None = None):
        """Strictly isolated bandit posterior update (Sci -> sci ONLY, Gen -> gen ONLY)."""
        if track == "SCIENTIFIC":
            self.scientific_router.update(arm, reward, metadata=metadata)
        elif track == "GENERALISED":
            self.general_router.update(arm, reward, metadata=metadata)
        else:
            raise ValueError(f"Cannot update router for unknown track: {track!r}")

    def get_all_stats(self) -> dict:
        return {
            "policy_version": POLICY_VERSION,
            "dual_routing_enabled": self.dual_routing_enabled,
            "scientific_router": self.scientific_router.get_stats(),
            "general_router": self.general_router.get_stats(),
        }

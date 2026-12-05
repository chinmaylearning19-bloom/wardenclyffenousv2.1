"""
legacy_router.py — Preserved Wardenclyffe v2 Three-Arm Thompson Sampling Bandit

Retains the exact ArmState, QueryFeatures, extract_features, LoadBearingRouter,
and route constants from `wardenclyffe_chat/router.py` so `dual_track_router.py`
can wrap and extend it into isolated scientific and generalised policies (AC-08, AC-09).
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass


@dataclass
class ArmState:
    """Beta distribution state for one bandit arm."""
    alpha: float = 1.0
    beta: float = 1.0
    total_pulls: int = 0
    total_reward: float = 0.0

    def sample(self) -> float:
        return random.betavariate(self.alpha, self.beta)

    def update(self, reward: float):
        reward = max(0.0, min(1.0, float(reward)))
        self.total_pulls += 1
        self.total_reward += reward
        if reward >= 0.5:
            self.alpha += reward
        else:
            self.beta += (1.0 - reward)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


SYMBOLIC_KEYWORDS = {
    "margolus", "levitin", "speed limit", "quantum speed",
    "snapshot duration", "π/2", "pi/2", "ξ", "xi",
    "dimensionless action", "bekenstein", "information bound",
    "14.2 bits", "14.23", "bremermann", "landauer",
    "holographic", "entropy", "planck time", "planck energy",
    "radiation epoch", "matter epoch", "dark energy epoch",
    "snapshot count", "cosmological", "arrow of time",
    "page-wootters", "wheeler-dewitt", "hamiltonian constraint",
    "conservation law", "symplectic", "verlet",
    "minimum dissipation", "clock resolution",
}

PHYSICS_KEYWORDS = {
    "simulate", "orbit", "collision", "pendulum", "trajectory",
    "projectile", "solar system", "gravity", "spring", "force",
    "energy conservation", "momentum", "run", "step", "kepler",
    "n-body", "body", "particle", "coulomb", "harmonic oscillator",
}

LLM_KEYWORDS = {
    "explain", "why", "how", "imagine", "what if", "compare",
    "analogy", "story", "describe", "help me understand",
    "in simple terms", "feynman", "intuition", "creative",
    "suggest", "brainstorm", "opinion", "draft",
}


@dataclass
class QueryFeatures:
    """Feature vector extracted from a query for routing."""
    symbolic_score: float = 0.0
    physics_score: float = 0.0
    llm_score: float = 0.0
    query_length: int = 0
    has_numbers: bool = False
    is_question: bool = False
    epistemic_energy: float = 0.0


def extract_features(query: str) -> QueryFeatures:
    q = query.lower().strip()
    features = QueryFeatures()
    features.query_length = len(q)
    features.is_question = q.endswith("?") or any(
        q.startswith(w)
        for w in ["what", "why", "how", "when", "where", "which", "can", "does", "is", "are"]
    )
    features.has_numbers = any(c.isdigit() for c in q)

    for kw in SYMBOLIC_KEYWORDS:
        if kw in q:
            features.symbolic_score += 1.0
    for kw in PHYSICS_KEYWORDS:
        if kw in q:
            features.physics_score += 1.0
    for kw in LLM_KEYWORDS:
        if kw in q:
            features.llm_score += 1.0

    total = features.symbolic_score + features.physics_score + features.llm_score + 0.01
    features.symbolic_score /= total
    features.physics_score /= total
    features.llm_score /= total
    return features


ROUTE_SYMBOLIC = 0
ROUTE_HYBRID = 1
ROUTE_LLM = 2

ROUTE_NAMES = {
    ROUTE_SYMBOLIC: "SYMBOLIC",
    ROUTE_HYBRID: "HYBRID",
    ROUTE_LLM: "LLM_CREATIVE",
}


class LoadBearingRouter:
    """Preserved three-arm Thompson Sampling bandit with configurable priors."""

    def __init__(
        self,
        state_file: str | None = None,
        priors: dict[int, tuple[float, float]] | None = None,
        use_physics_bias: bool = True,
    ):
        default_priors = priors or {
            ROUTE_SYMBOLIC: (5.0, 1.0),
            ROUTE_HYBRID: (3.0, 2.0),
            ROUTE_LLM: (2.0, 3.0),
        }
        self.arms = {
            arm: ArmState(alpha=a, beta=b)
            for arm, (a, b) in default_priors.items()
        }
        self.use_physics_bias = use_physics_bias
        self.history: list[dict] = []
        self.state_file = state_file
        if state_file and os.path.exists(state_file):
            self._load_state()

    def route(self, features: QueryFeatures, epistemic_energy: float = 0.0) -> int:
        samples = {arm: state.sample() for arm, state in self.arms.items()}

        if features.symbolic_score == 0.0 and features.physics_score == 0.0:
            samples[ROUTE_LLM] += 1.0

        if self.use_physics_bias and epistemic_energy > 0:
            plasticity = 1.0 / (1.0 + epistemic_energy * 1e6)
            samples[ROUTE_SYMBOLIC] += (1.0 - plasticity) * 0.3
            samples[ROUTE_LLM] += plasticity * 0.2

        if features.symbolic_score > 0.4:
            samples[ROUTE_SYMBOLIC] += 0.5
        if features.physics_score > 0.4:
            samples[ROUTE_HYBRID] += 0.3
        if features.llm_score > 0.5:
            samples[ROUTE_LLM] += 0.3

        if self.use_physics_bias and features.symbolic_score > 0.6:
            return ROUTE_SYMBOLIC

        return max(samples, key=samples.get)

    def update(self, arm: int, reward: float, metadata: dict | None = None):
        self.arms[arm].update(reward)
        entry = {
            "arm": arm,
            "arm_name": ROUTE_NAMES[arm],
            "reward": round(float(reward), 4),
        }
        if metadata:
            entry.update(metadata)
        self.history.append(entry)
        if self.state_file:
            self._save_state()

    def get_stats(self) -> dict:
        return {
            ROUTE_NAMES[arm]: {
                "mean_reward": round(state.mean, 3),
                "total_pulls": state.total_pulls,
                "alpha": round(state.alpha, 2),
                "beta": round(state.beta, 2),
            }
            for arm, state in self.arms.items()
        }

    def compute_groundedness(self, response: str, symbolic_checks: list) -> float:
        if not symbolic_checks:
            return 0.6
        total_confidence = sum(c["confidence"] for c in symbolic_checks)
        max_possible = len(symbolic_checks) * 1.0
        contradictions = 0
        response_lower = response.lower()
        WRONG_CLAIMS = [
            ("ℏ/e", "should be πℏ/(2e)"),
            ("hbar/e", "should be πℏ/(2e)"),
            ("h/e", "should be πh/(4πe) = πℏ/(2e)"),
        ]
        for wrong, _ in WRONG_CLAIMS:
            if wrong in response_lower:
                contradictions += 1
        if contradictions > 0:
            return max(0.0, 0.3 - contradictions * 0.15)
        return min(1.0, total_confidence / max_possible)

    def _save_state(self):
        state = {
            str(arm): {
                "alpha": s.alpha,
                "beta": s.beta,
                "pulls": s.total_pulls,
                "reward": s.total_reward,
            }
            for arm, s in self.arms.items()
        }
        try:
            os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save router state file: {e}")

    def _load_state(self):
        try:
            with open(self.state_file, encoding="utf-8") as f:
                state = json.load(f)
            for arm_str, data in state.items():
                arm = int(arm_str)
                if arm in self.arms:
                    self.arms[arm].alpha = float(data["alpha"])
                    self.arms[arm].beta = float(data["beta"])
                    self.arms[arm].total_pulls = int(data["pulls"])
                    self.arms[arm].total_reward = float(data["reward"])
        except Exception:
            pass

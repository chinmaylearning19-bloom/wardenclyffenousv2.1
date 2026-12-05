"""
session_kg.py — Preserved Layer 3 SessionKG, Epistemic States & NOUS Reasoning Rules

Preserves NOUS v2.0 `SessionKG` (4 epistemic states: KNOWN_TRUE, HYPOTHESISED,
CONJECTURED, UNKNOWN), gap detection, hypothesis abduction, bisociative analogies,
novelty certificates, and DeepProbLog-style neural predicate scoring (AC-23),
while keeping verification lifecycle strictly orthogonal (Section 4.5 / 9.5).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


EPISTEMIC = ("KNOWN_TRUE", "HYPOTHESISED", "CONJECTURED", "UNKNOWN")


@dataclass
class Triple:
    subject: str
    predicate: str
    obj: str
    confidence: float = 1.0
    epistemic: str = "KNOWN_TRUE"
    source: str = "KG"
    year: str = ""
    evidence_level: str = "C"
    falsifiability: float = 0.5
    lifecycle_status: str = "SESSION_ONLY"


@dataclass
class KGNode:
    id: str
    type: str
    name: str
    attrs: dict = field(default_factory=dict)
    centrality: float = 0.0
    clustering: float = 0.0
    lifecycle_status: str = "SESSION_ONLY"


@dataclass
class Anomaly:
    id: str
    description: str
    domain: str
    unexplained: bool = True


class SessionKG:
    """Layer 3 in-session knowledge graph preserving the 4-state epistemic model."""

    def __init__(self):
        self.nodes: dict[str, KGNode] = {}
        self.triples: list[Triple] = []
        self.anomalies: list[Anomaly] = []
        self.contradictions: list[tuple[Triple, Triple]] = []

    def add_node(self, node: KGNode):
        self.nodes[node.id] = node

    def add_triple(self, t: Triple):
        if t.epistemic not in EPISTEMIC:
            raise ValueError(f"Invalid epistemic state {t.epistemic!r}; expected one of {EPISTEMIC}")
        for existing in self.triples:
            if (
                existing.subject == t.subject
                and existing.predicate == t.predicate
                and existing.obj != t.obj
                and abs(existing.confidence - t.confidence) < 0.15
            ):
                self.contradictions.append((existing, t))
        self.triples.append(t)

    def add_anomaly(self, a: Anomaly):
        self.anomalies.append(a)

    def metrics(self) -> dict:
        n = max(len(self.nodes), 1)
        e = max(len(self.triples), 1)

        adj = {node_id: set() for node_id in self.nodes}
        for t in self.triples:
            if t.subject in adj and t.obj in adj:
                adj[t.subject].add(t.obj)
                adj[t.obj].add(t.subject)

        clustering_coeffs = []
        for node, neighbors in adj.items():
            k = len(neighbors)
            if k < 2:
                clustering_coeffs.append(0.0)
                continue
            links = 0
            for n1 in neighbors:
                for n2 in neighbors:
                    if n1 != n2 and n2 in adj[n1]:
                        links += 1
            links //= 2
            clustering_coeffs.append((2.0 * links) / (k * (k - 1)))

        avg_clustering = sum(clustering_coeffs) / max(len(clustering_coeffs), 1)
        anomaly_density = len(self.anomalies) / n
        contradiction_rate = len(self.contradictions) / e
        path_entropy = -math.log(max(avg_clustering, 0.01)) * (e / n) if e > 0 else 0.0

        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.triples),
            "density": len(self.triples) / n,
            "avg_clustering": round(avg_clustering, 4),
            "path_entropy": round(path_entropy, 4),
            "anomaly_density": round(anomaly_density, 4),
            "contradiction_rate": round(contradiction_rate, 4),
        }

    def snapshot(self) -> dict:
        return {
            "nodes": [{"id": n.id, "type": n.type, "name": n.name, "lifecycle_status": n.lifecycle_status} for n in self.nodes.values()],
            "triples": [
                {
                    "subject": t.subject,
                    "predicate": t.predicate,
                    "object": t.obj,
                    "epistemic": t.epistemic,
                    "confidence": t.confidence,
                    "lifecycle_status": t.lifecycle_status,
                }
                for t in self.triples
            ],
            "anomalies": [{"id": a.id, "description": a.description, "domain": a.domain} for a in self.anomalies],
            "contradictions": [
                {"claim_1": f"{c[0].subject} {c[0].predicate} {c[0].obj}", "claim_2": f"{c[1].subject} {c[1].predicate} {c[1].obj}"}
                for c in self.contradictions
            ],
            "metrics": self.metrics(),
        }


class NOUSReasoner:
    """Preserved DeepProbLog-style rules: gap detection, abduction, bisociative analogy."""

    KNOWN_ANALOGIES = [
        {
            "source_domain": "Quantum Speed Limits (Margolus-Levitin)",
            "target_domain": "Discrete Computational Scheduling",
            "bridge_concept": "Energy-Scaled Step Budget",
            "insight": "Just as physical evolution scales snapshot duration inversely with energy (architectural analogy, not a physical bound on LLM cognition), adaptive scheduling allocates deeper reasoning when surprise/complexity rises.",
            "novelty_tier": "NOVEL",
            "keywords": ["energy", "snapshot", "time", "clock", "quantum", "speed"],
        },
        {
            "source_domain": "Symplectic Mechanics (Velocity-Verlet)",
            "target_domain": "Long-Horizon State Continuity",
            "bridge_concept": "Structure-Preserving Invariants",
            "insight": "Symplectic integrators conserve phase-space structure rather than drifting monotonically; similarly, preserving equations and assumptions across mode handoffs prevents conversational drift.",
            "novelty_tier": "DISRUPTIVE",
            "keywords": ["orbit", "verlet", "symplectic", "conservation", "pendulum", "kepler"],
        },
        {
            "source_domain": "Evolutionary Biology",
            "target_domain": "Drug Resistance",
            "bridge_concept": "Selection Pressure",
            "insight": "Drug resistance evolves via the same selection pressure mechanism as speciation. Rotating drug classes mimics environmental heterogeneity.",
            "novelty_tier": "NOVEL",
            "keywords": ["resistance", "cancer", "bacteria", "evolution"],
        },
        {
            "source_domain": "Materials Science (Phase Transitions)",
            "target_domain": "Cellular State Transitions",
            "bridge_concept": "Critical Temperature",
            "insight": "Cell fate decisions may follow phase transition dynamics where small perturbations near a threshold flip system state.",
            "novelty_tier": "DISRUPTIVE",
            "keywords": ["cell", "stem", "differentiation", "epigenetic", "transition"],
        },
    ]

    def evaluate_neural_predicate(self, predicate_name: str, args: list[str]) -> float:
        """Deterministic fallback / DeepProbLog probabilistic predicate evaluator."""
        if not args:
            return 0.5
        a = " ".join(args).lower()
        if predicate_name == "semantic_similarity" and len(args) >= 2:
            w1 = set(args[0].lower().split())
            w2 = set(args[1].lower().split())
            union = w1 | w2
            return round(len(w1 & w2) / len(union), 3) if union else 0.0
        if predicate_name == "anomaly_novelty":
            return 0.8 if any(k in a for k in ("paradox", "contradict", "unexpected", "anomaly")) else 0.45
        if predicate_name == "structural_isomorphism":
            return 0.72 if any(k in a for k in ("energy", "flow", "entropy", "network", "oscillator")) else 0.4
        return 0.55

    def detect_gaps(self, kg: SessionKG) -> list[dict]:
        gaps = []
        for c1, c2 in kg.contradictions:
            gaps.append({
                "type": "THEORETICAL_GAP",
                "priority": "CRITICAL",
                "description": f"Contradiction: '{c1.subject} {c1.predicate} {c1.obj}' vs '{c2.subject} {c2.predicate} {c2.obj}'",
                "action": "Resolve via scope/unit inspection or independent verification",
            })
        for a in kg.anomalies:
            gaps.append({
                "type": "EMPIRICAL_GAP",
                "priority": "HIGH",
                "description": a.description,
                "action": "Abduct minimal falsifiable hypothesis",
            })
        if kg.metrics()["density"] < 1.5 and kg.nodes:
            gaps.append({
                "type": "COVERAGE_GAP",
                "priority": "MEDIUM",
                "description": "Session knowledge graph is sparse — additional grounded evidence needed.",
                "action": "Retrieve verified facts or run deterministic simulation",
            })
        return gaps

    def abduct_hypotheses(self, kg: SessionKG, query: str) -> list[dict]:
        hypotheses = []
        for anomaly in kg.anomalies[:3]:
            related = [
                t for t in kg.triples
                if any(w in anomaly.description.lower() for w in t.subject.lower().split() + t.obj.lower().split())
            ]
            conf = min(0.85, 0.5 + len(related) * 0.1)
            hypotheses.append({
                "statement": f"Abduced hypothesis for '{anomaly.description[:60]}': an unmodeled constraint or regime boundary explains the observed deviation.",
                "type": "ABDUCED",
                "epistemic_state": "CONJECTURED",
                "lifecycle_status": "SESSION_ONLY",
                "confidence": round(conf, 2),
                "falsification": "Falsified if controlled reproduction under identical scope/units eliminates the deviation.",
                "testability": 0.75,
            })
        return hypotheses

    def find_analogies(self, query: str, physics: dict) -> list[dict]:
        if not physics.get("bisociation_active") and physics.get("inference_mode") not in ("DEEP_ANALOGY", "BISOCIATION"):
            return []
        q_lower = query.lower()
        scored = []
        for item in self.KNOWN_ANALOGIES:
            score = sum(1 for kw in item["keywords"] if kw in q_lower)
            if score > 0:
                scored.append({**item, "relevance_score": score})
        if not scored and physics.get("bisociation_active"):
            scored.append({**self.KNOWN_ANALOGIES[0], "relevance_score": 1})
        return sorted(scored, key=lambda x: -x["relevance_score"])[:2]

    def issue_novelty_certificate(self, idea: dict, physics: dict) -> dict:
        n1 = float(idea.get("originality", 70.0))
        n2 = float(idea.get("structural_novelty", 68.0))
        n3 = 85.0 if idea.get("type") == "ANALOGY" else 55.0
        n4 = float(idea.get("testability", 0.75)) * 100.0
        total = 0.28 * n1 + 0.24 * n2 + 0.22 * n3 + 0.26 * n4
        tier = (
            "PARADIGMATIC" if total > 90 else
            "DISRUPTIVE" if total > 75 else
            "NOVEL" if total > 55 else
            "ADJACENT"
        )
        return {
            **idea,
            "novelty_score": round(total, 1),
            "novelty_tier": tier,
            "physics_context": {
                "energy": physics.get("epistemic_energy"),
                "plasticity": physics.get("conceptual_plasticity"),
                "mode": physics.get("inference_mode"),
                "snapshot": physics.get("snapshot"),
            },
        }

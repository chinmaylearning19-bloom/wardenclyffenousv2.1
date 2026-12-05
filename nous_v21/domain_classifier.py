"""
domain_classifier.py — Structured Domain Classifier & MIXED Decomposer (PRD Section 4.7)

Classifies every request BEFORE route selection into:
  - SCIENTIFIC
  - GENERALISED
  - MIXED (with dependency-ordered subquestions)
  - UNCERTAIN (never defaults silently to GENERALISED)

Also handles the rule: `'Scientific' is not synonymous with any question
containing a number; 'generalised' is not synonymous with every non-technical question.`
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


SCIENTIFIC_SIGNALS = {
    "physics", "quantum", "margolus", "levitin", "mandelstam", "tamm",
    "bekenstein", "bremermann", "landauer", "holographic", "entropy",
    "thermodynamics", "cosmology", "radiation epoch", "matter epoch", "dark energy",
    "hamiltonian", "lagrangian", "symplectic", "verlet", "kepler", "orbit",
    "pendulum", "harmonic oscillator", "phase space", "schrodinger", "wavefunction",
    "kinetic energy", "potential energy", "momentum", "force", "gravity", "newton",
    "relativity", "photon", "electron", "proton", "atom", "molecular",
    "derive", "derivation", "equation", "theorem", "proof", "joule", "kelvin",
    "hbar", "planck", "snapshot", "dimensionless action", "bisociation",
    "abduction", "falsification", "gene", "protein", "tp53", "brca1", "pathway",
    "battery energy density", "electrochemistry", "lithium", "voltage", "watt",
    "simulate", "projectile", "collision", "solar system", "uncertainty principle",
}

GENERALISED_SIGNALS = {
    "draft", "email", "message", "follow-up", "meeting", "schedule", "agenda",
    "summarize", "summary", "rewrite", "tone", "bullet points", "marketing",
    "market implications", "business", "strategy", "pricing", "roadmap",
    "customer", "interview", "resume", "cover letter", "greeting", "hello", "hi",
    "brainstorm", "checklist", "todo", "recipe", "travel", "weekend",
    "supply chain cost", "budget", "stakeholder", "adoption", "commercial",
}

MIXED_CONJUNCTIONS = (
    " and its ", " with the market", " market implications", " business impact",
    " practical implications", " explain to a non-technical", " draft an email about",
    " summarize the physics", " policy implications", " commercialize", " cost vs ",
)

SYMBOLIC_COMPUTATION_SIGNALS = {
    "calculate", "compute", "evaluate", "simulate", "run", "step",
    "margolus", "levitin", "bremermann", "landauer", "kepler", "pendulum",
    "collision", "projectile", "solar system", "dimensionless action", "14.23",
    "snapshot duration", "minimum time",
}

EXTERNAL_EVIDENCE_SIGNALS = {
    "latest", "recent", "2025", "2026", "paper", "study", "citation",
    "evidence", "proven law", "is this true", "verify", "benchmark", "source",
}

FORMAL_COMPLEXITY_SIGNALS = {
    "derive", "derivation", "prove", "proof", "formal", "research",
    "hamiltonian", "dirac", "page-wootters", "wheeler-dewitt", "rigorous",
}


@dataclass
class SubQuestion:
    sub_id: str
    text: str
    domain: str  # SCIENTIFIC | GENERALISED
    depends_on: list[str] = field(default_factory=list)
    merge_role: str = "supporting"


@dataclass
class DomainClassification:
    domain: str  # SCIENTIFIC | GENERALISED | MIXED | UNCERTAIN
    confidence: float
    subject: str
    subtopics: list[str]
    complexity: str  # routine | multi_step | derivation_research
    requires_symbolic_computation: bool
    operation_type: str | None
    requires_external_evidence: bool
    evidence_reason: str | None
    decomposition: list[SubQuestion] = field(default_factory=list)
    merge_instructions: str = ""
    reason_codes: list[str] = field(default_factory=list)
    clarification_question: str | None = None

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "confidence": round(self.confidence, 3),
            "subject": self.subject,
            "subtopics": self.subtopics,
            "complexity": self.complexity,
            "requires_symbolic_computation": self.requires_symbolic_computation,
            "operation_type": self.operation_type,
            "requires_external_evidence": self.requires_external_evidence,
            "evidence_reason": self.evidence_reason,
            "decomposition": [
                {
                    "sub_id": s.sub_id,
                    "text": s.text,
                    "domain": s.domain,
                    "depends_on": s.depends_on,
                    "merge_role": s.merge_role,
                }
                for s in self.decomposition
            ],
            "merge_instructions": self.merge_instructions,
            "reason_codes": self.reason_codes,
            "clarification_question": self.clarification_question,
        }


def _match_signals(q_lower: str, signals: set[str]) -> list[str]:
    hits = []
    for sig in signals:
        if " " in sig:
            if sig in q_lower:
                hits.append(sig)
        else:
            if re.search(rf"\b{re.escape(sig)}\b", q_lower):
                hits.append(sig)
    return hits


def _decompose_mixed_query(query: str, sci_hits: list[str], gen_hits: list[str]) -> tuple[list[SubQuestion], str]:
    q_lower = query.lower()
    # Split cleanly around common conjunctions when possible
    split_match = re.split(r"\b(?:with|and also|plus|alongside)\b", query, maxsplit=1, flags=re.IGNORECASE)
    if len(split_match) == 2 and len(split_match[0].strip()) > 6 and len(split_match[1].strip()) > 6:
        left, right = split_match[0].strip(), split_match[1].strip()
        left_sci = len(_match_signals(left.lower(), SCIENTIFIC_SIGNALS))
        right_sci = len(_match_signals(right.lower(), SCIENTIFIC_SIGNALS))
        if left_sci >= right_sci:
            sci_text, gen_text = left, right
        else:
            sci_text, gen_text = right, left
    else:
        sci_text = f"Scientific analysis of ({', '.join(sci_hits[:4])}) for: {query}"
        gen_text = f"Practical / generalised implications ({', '.join(gen_hits[:4])}) for: {query}"

    subqs = [
        SubQuestion(
            sub_id="sub_sci_1",
            text=sci_text,
            domain="SCIENTIFIC",
            depends_on=[],
            merge_role="scientific_grounding",
        ),
        SubQuestion(
            sub_id="sub_gen_1",
            text=gen_text,
            domain="GENERALISED",
            depends_on=["sub_sci_1"],
            merge_role="generalised_implications",
        ),
    ]
    merge_instr = (
        "Present the verified/grounded scientific basis first (tagged [SCIENTIFIC]), "
        "followed by the plain-English practical/general synthesis (tagged [GENERALISED]), "
        "preserving track provenance without copying scientific facts into generalised memory."
    )
    return subqs, merge_instr


def classify_request(query: str, shared_context: dict | None = None) -> DomainClassification:
    """Classify a user request according to the Section 4.7 contract."""
    q = (query or "").strip()
    q_lower = q.lower()
    shared_context = shared_context or {}

    sci_hits = _match_signals(q_lower, SCIENTIFIC_SIGNALS)
    gen_hits = _match_signals(q_lower, GENERALISED_SIGNALS)
    sym_hits = _match_signals(q_lower, SYMBOLIC_COMPUTATION_SIGNALS)
    ev_hits = _match_signals(q_lower, EXTERNAL_EVIDENCE_SIGNALS)
    formal_hits = _match_signals(q_lower, FORMAL_COMPLEXITY_SIGNALS)

    reason_codes: list[str] = []
    if sci_hits:
        reason_codes.append(f"SCI_SIGNALS:{len(sci_hits)}")
    if gen_hits:
        reason_codes.append(f"GEN_SIGNALS:{len(gen_hits)}")
    if sym_hits:
        reason_codes.append("REQUIRES_SYMBOLIC_COMP")
    if ev_hits:
        reason_codes.append("REQUIRES_EXTERNAL_EVIDENCE")

    # Complexity classification
    if formal_hits or len(q.split()) > 35:
        complexity = "derivation_research"
    elif len(q.split()) > 14 or (sci_hits and gen_hits) or "compare" in q_lower:
        complexity = "multi_step"
    else:
        complexity = "routine"

    requires_symbolic = bool(sym_hits) or any(
        w in q_lower for w in ("margolus", "levitin", "14.23", "xi", "snapshot", "verlet", "simulate")
    )
    op_type = None
    if requires_symbolic:
        if any(p in q_lower for p in ("kepler", "pendulum", "collision", "projectile", "solar", "simulate")):
            op_type = "snapshot_physics_simulation"
        elif any(c.isdigit() for c in q_lower):
            op_type = "deterministic_physics_calculation"
        else:
            op_type = "symbolic_theorem_lookup"

    requires_evidence = bool(ev_hits)
    evidence_reason = None
    if requires_evidence:
        if any(w in q_lower for w in ("latest", "recent", "2025", "2026")):
            evidence_reason = "recency"
        elif any(w in q_lower for w in ("paper", "study", "citation", "source")):
            evidence_reason = "citation"
        elif any(w in q_lower for w in ("proven law", "is this true", "verify")):
            evidence_reason = "contested_claim"
        else:
            evidence_reason = "niche_fact"

    # Explicit ambiguity / UNCERTAIN detection (never silently default to GENERALISED)
    ambiguous_phrases = (
        "explain the bound", "compare the two", "is this true", "what about the other one",
        "check this", "fix it", "run it", "that formula",
    )
    prior_domain = shared_context.get("last_domain")
    is_short_vague = len(q.split()) <= 4 and not sci_hits and not gen_hits
    has_ambiguous_ref = any(p in q_lower for p in ambiguous_phrases) and not sci_hits and not prior_domain

    if has_ambiguous_ref or (is_short_vague and q_lower not in ("hi", "hello", "hey", "thanks", "thank you")):
        reason_codes.append("AMBIGUOUS_INTENT")
        return DomainClassification(
            domain="UNCERTAIN",
            confidence=0.38,
            subject="ambiguous",
            subtopics=[],
            complexity="routine",
            requires_symbolic_computation=False,
            operation_type=None,
            requires_external_evidence=False,
            evidence_reason=None,
            reason_codes=reason_codes,
            clarification_question=(
                "Could you clarify whether you want a scientific/physics derivation or a general plain-English answer, "
                "and specify the concept or formula you are referring to?"
            ),
        )

    # Check for MIXED queries (both scientific and generalised intent)
    has_mixed_pattern = any(pat in q_lower for pat in MIXED_CONJUNCTIONS)
    if (sci_hits and gen_hits) or (sci_hits and has_mixed_pattern):
        subqs, merge_instr = _decompose_mixed_query(q, sci_hits, gen_hits)
        reason_codes.append("MIXED_DECOMPOSED")
        conf = min(0.95, 0.72 + 0.05 * (len(sci_hits) + len(gen_hits)))
        return DomainClassification(
            domain="MIXED",
            confidence=conf,
            subject=sci_hits[0],
            subtopics=(sci_hits + gen_hits)[:5],
            complexity=complexity if complexity != "routine" else "multi_step",
            requires_symbolic_computation=requires_symbolic,
            operation_type=op_type,
            requires_external_evidence=requires_evidence,
            evidence_reason=evidence_reason,
            decomposition=subqs,
            merge_instructions=merge_instr,
            reason_codes=reason_codes,
        )

    # Continuation follow-up inheriting scientific context (e.g. "show Level 3 derivation" or "go deeper")
    followup_sci_cues = (
        "level 1", "level 2", "level 3", "level 4", "derive", "derivation",
        "more rigorous", "intuition", "what happens if", "why does that hold",
    )
    if not sci_hits and not gen_hits and prior_domain == "SCIENTIFIC" and any(c in q_lower for c in followup_sci_cues):
        reason_codes.append("FOLLOWUP_INHERITS_SCIENTIFIC")
        return DomainClassification(
            domain="SCIENTIFIC",
            confidence=0.82,
            subject=shared_context.get("last_subject", "physics"),
            subtopics=shared_context.get("last_subtopics", []),
            complexity="derivation_research" if "level 3" in q_lower or "level 4" in q_lower or "deriv" in q_lower else "multi_step",
            requires_symbolic_computation=requires_symbolic,
            operation_type=op_type,
            requires_external_evidence=requires_evidence,
            evidence_reason=evidence_reason,
            reason_codes=reason_codes,
        )

    # Clear SCIENTIFIC
    if sci_hits and not gen_hits:
        conf = min(0.98, 0.76 + 0.06 * len(sci_hits))
        return DomainClassification(
            domain="SCIENTIFIC",
            confidence=conf,
            subject=sci_hits[0],
            subtopics=sci_hits[:5],
            complexity=complexity,
            requires_symbolic_computation=requires_symbolic,
            operation_type=op_type,
            requires_external_evidence=requires_evidence,
            evidence_reason=evidence_reason,
            reason_codes=reason_codes,
        )

    # Clear GENERALISED (even if query contains numbers like "3 bullet points")
    if gen_hits or any(g in q_lower for g in ("hello", "hi", "hey", "thanks", "help me write", "explain how to organize")):
        reason_codes.append("GENERALISED_INTENT")
        conf = min(0.95, 0.78 + 0.05 * len(gen_hits))
        return DomainClassification(
            domain="GENERALISED",
            confidence=conf,
            subject=gen_hits[0] if gen_hits else "general_assistant",
            subtopics=gen_hits[:5],
            complexity=complexity,
            requires_symbolic_computation=False,
            operation_type=None,
            requires_external_evidence=requires_evidence,
            evidence_reason=evidence_reason,
            reason_codes=reason_codes,
        )

    # Moderate length general question with no scientific signals -> GENERALISED with calibrated confidence
    if len(q.split()) >= 5:
        reason_codes.append("OPEN_GENERAL_QUERY")
        return DomainClassification(
            domain="GENERALISED",
            confidence=0.72,
            subject="general",
            subtopics=[],
            complexity=complexity,
            requires_symbolic_computation=False,
            operation_type=None,
            requires_external_evidence=requires_evidence,
            evidence_reason=evidence_reason,
            reason_codes=reason_codes,
        )

    reason_codes.append("LOW_CONFIDENCE_UNCERTAIN")
    return DomainClassification(
        domain="UNCERTAIN",
        confidence=0.45,
        subject="uncertain",
        subtopics=[],
        complexity="routine",
        requires_symbolic_computation=False,
        operation_type=None,
        requires_external_evidence=False,
        evidence_reason=None,
        reason_codes=reason_codes,
        clarification_question="Would you like a physics/scientific breakdown or a plain-English general response?",
    )

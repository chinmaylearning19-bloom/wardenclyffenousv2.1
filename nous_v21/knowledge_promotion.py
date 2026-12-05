"""
knowledge_promotion.py — Three-Layer Knowledge Curation, Gates & Rollback (PRD Section 9)

Implements:
  - Orthogonal VerificationLifecycle enum (separate from SessionKG EPISTEMIC states).
  - Minimum FactRecord schema (Section 9.6).
  - Atomic claim extraction (excluding opinions/preferences).
  - Semantic deduplication & scope/unit-aware contradiction detection.
  - Strict Q > 0.95 nomination + domain-specific hard gates:
      * GENERALISED: Q > 0.95 + provenance + dedup/conflict pass -> auto-promote to GENERAL_VERIFIED
      * SCIENTIFIC:  Q > 0.95 + provenance + scope/units -> SCIENTIFIC_PENDING_VERIFICATION;
                     enters SCIENTIFIC_VERIFIED ONLY after independent verification pass.
      * LAYER 1 (14 Immutable Theorems): HARD WRITE-LOCK (automated writes raise Layer1ImmutabilityError).
  - Versioned promotions, supersessions, and reversible rollback with AuditLogger trail.
"""
from __future__ import annotations

import copy
import datetime as _dt
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum

from nous_v21.audit_logger import AuditLogger
from nous_v21.layer1_theorems import LAYER1_STORE, Layer1ImmutabilityError, SYMBOLIC_FACTS


class VerificationLifecycle(str, Enum):
    IMMUTABLE_CORE = "IMMUTABLE_CORE"
    SCIENTIFIC_VERIFIED = "SCIENTIFIC_VERIFIED"
    SCIENTIFIC_PENDING_VERIFICATION = "SCIENTIFIC_PENDING_VERIFICATION"
    GENERAL_VERIFIED = "GENERAL_VERIFIED"
    GENERAL_PENDING_REVIEW = "GENERAL_PENDING_REVIEW"
    SESSION_ONLY = "SESSION_ONLY"
    REJECTED = "REJECTED"
    SUPERSEDED = "SUPERSEDED"


OPINION_PREFIXES = (
    "i think", "in my opinion", "you might want", "try ", "consider ",
    "i recommend", "it feels", "perhaps", "maybe", "hello", "sure,",
)


@dataclass
class FactCandidate:
    statement: str
    domain: str  # SCIENTIFIC | GENERALISED
    source_span: str
    claim_scope: str = "general"
    assumptions: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    validity_period: str = "standing"
    source_type: str = "model_synthesis"
    source_references: list[str] = field(default_factory=list)
    derivation_trace: str = ""
    epistemic_state: str = "HYPOTHESISED"


@dataclass
class FactRecord:
    fact_id: str
    domain: str
    canonical_statement: str
    claim_scope: str
    assumptions: list[str]
    units: list[str]
    validity_period: str
    epistemic_state: str
    lifecycle_status: str
    source_response_id: str
    source_conversation_id: str
    source_type: str
    source_references: list[str]
    derivation_trace: str
    groundedness_score: float
    independent_verification_result: dict
    quality_score: float
    user_feedback_snapshot: dict
    duplicate_of: str | None = None
    conflicts_with: list[str] = field(default_factory=list)
    supersedes: str | None = None
    created_at: str = ""
    verified_at: str | None = None
    last_checked_at: str = ""
    record_version: int = 1
    audit_event_id: str = ""

    def to_dict(self) -> dict:
        return {
            "fact_id": self.fact_id,
            "domain": self.domain,
            "canonical_statement": self.canonical_statement,
            "claim_scope": self.claim_scope,
            "assumptions": list(self.assumptions),
            "units": list(self.units),
            "validity_period": self.validity_period,
            "epistemic_state": self.epistemic_state,
            "lifecycle_status": self.lifecycle_status,
            "source_response_id": self.source_response_id,
            "source_conversation_id": self.source_conversation_id,
            "source_type": self.source_type,
            "source_references": list(self.source_references),
            "derivation_trace": self.derivation_trace,
            "groundedness_score": round(self.groundedness_score, 4),
            "independent_verification_result": copy.deepcopy(self.independent_verification_result),
            "quality_score": round(self.quality_score, 4),
            "user_feedback_snapshot": copy.deepcopy(self.user_feedback_snapshot),
            "duplicate_of": self.duplicate_of,
            "conflicts_with": list(self.conflicts_with),
            "supersedes": self.supersedes,
            "created_at": self.created_at,
            "verified_at": self.verified_at,
            "last_checked_at": self.last_checked_at,
            "record_version": self.record_version,
            "audit_event_id": self.audit_event_id,
        }


def _tokenize_semantic(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    stop = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "for", "and", "or", "that", "this", "with", "by", "as"}
    return {t for t in tokens if t not in stop and len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_atomic_candidates(
    response_text: str,
    domain: str,
    source_references: list[str] | None = None,
    derivation_trace: str = "",
) -> list[FactCandidate]:
    """Extract atomic factual claims; exclude opinions, directives, and questions."""
    source_references = source_references or []
    candidates: list[FactCandidate] = []
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", response_text or "")

    for sent in raw_sentences:
        s = sent.strip().lstrip("-*# ")
        if len(s) < 24 or s.endswith("?"):
            continue
        s_lower = s.lower()
        if any(s_lower.startswith(p) for p in OPINION_PREFIXES):
            continue
        if "heuristic note" in s_lower or "clarify" in s_lower:
            continue

        units = re.findall(r"\b(?:joules?|seconds?|bits/s|bits|kelvin|meters?|kg|watts?|j/k|hz)\b", s_lower)
        is_sci = domain == "SCIENTIFIC" or bool(units) or any(
            k in s_lower for k in ("energy", "quantum", "entropy", "margolus", "verlet", "equation", "theorem", "planck", "joule")
        )
        cand_domain = "SCIENTIFIC" if is_sci else "GENERALISED"
        candidates.append(
            FactCandidate(
                statement=s[:300],
                domain=cand_domain,
                source_span=s[:180],
                claim_scope="physics_regime" if cand_domain == "SCIENTIFIC" else "general_context",
                assumptions=["standard_regime"] if cand_domain == "SCIENTIFIC" else [],
                units=sorted(set(units)),
                source_type="deterministic_trace" if derivation_trace else "grounded_synthesis",
                source_references=list(source_references),
                derivation_trace=derivation_trace,
                epistemic_state="HYPOTHESISED" if cand_domain == "SCIENTIFIC" else "KNOWN_TRUE",
            )
        )
        if len(candidates) >= 4:
            break
    return candidates


class KnowledgeCurationManager:
    """Manages Layer 2A (Scientific), Layer 2B (Generalised), and Layer 1 write-lock."""

    Q_NOMINATION_THRESHOLD = 0.95

    def __init__(self, audit_logger: AuditLogger):
        self.audit_logger = audit_logger
        self.scientific_verified: dict[str, FactRecord] = {}
        self.scientific_pending: dict[str, FactRecord] = {}
        self.general_verified: dict[str, FactRecord] = {}
        self.rejected_records: dict[str, FactRecord] = {}
        self.version_history: dict[str, list[dict]] = {}
        self.writes_enabled: bool = True

    def attempt_layer1_write(self, *args, **kwargs):
        """Always fails loudly and records an audit event (AC-11, AC-19)."""
        self.audit_logger.log("LAYER1_WRITE_BLOCKED", {"reason": "Automated write attempt to Layer 1 blocked."})
        LAYER1_STORE.promote_to_layer1(*args, **kwargs)

    def retrieve_verified(self, query: str, track: str, limit: int = 3) -> list[dict]:
        q_tokens = _tokenize_semantic(query)
        store = self.scientific_verified if track == "SCIENTIFIC" else self.general_verified
        scored = []
        for rec in store.values():
            if rec.lifecycle_status in (VerificationLifecycle.SUPERSEDED.value, VerificationLifecycle.REJECTED.value):
                continue
            sim = _jaccard(q_tokens, _tokenize_semantic(rec.canonical_statement))
            if sim > 0.1:
                scored.append((sim, rec.to_dict()))
        scored.sort(key=lambda x: -x[0])
        return [item[1] for item in scored[:limit]]

    def _find_semantic_duplicate(self, candidate: FactCandidate) -> str | None:
        c_tokens = _tokenize_semantic(candidate.statement)
        if candidate.domain == "SCIENTIFIC":
            for fid, tfact in SYMBOLIC_FACTS.items():
                if _jaccard(c_tokens, _tokenize_semantic(tfact.statement)) >= 0.72:
                    return f"Layer1:{fid}"
            for fid, rec in list(self.scientific_verified.items()) + list(self.scientific_pending.items()):
                if rec.lifecycle_status != VerificationLifecycle.SUPERSEDED.value:
                    if _jaccard(c_tokens, _tokenize_semantic(rec.canonical_statement)) >= 0.78:
                        return fid
        else:
            for fid, rec in self.general_verified.items():
                if rec.lifecycle_status != VerificationLifecycle.SUPERSEDED.value:
                    if _jaccard(c_tokens, _tokenize_semantic(rec.canonical_statement)) >= 0.78:
                        return fid
        return None

    def _detect_conflicts(self, candidate: FactCandidate) -> list[str]:
        conflicts: list[str] = []
        c_lower = candidate.statement.lower()
        c_tokens = _tokenize_semantic(candidate.statement)
        store = self.scientific_verified if candidate.domain == "SCIENTIFIC" else self.general_verified

        # Check explicit numeric/negation contradiction within matching scope & units
        neg_cues = ("not ", "never ", "false ", "impossible ", "violates ")
        cand_neg = any(n in c_lower for n in neg_cues)
        for fid, rec in store.items():
            if rec.lifecycle_status == VerificationLifecycle.SUPERSEDED.value:
                continue
            if rec.claim_scope != candidate.claim_scope:
                continue
            if candidate.units and rec.units and set(candidate.units) != set(rec.units):
                continue
            sim = _jaccard(c_tokens, _tokenize_semantic(rec.canonical_statement))
            rec_neg = any(n in rec.canonical_statement.lower() for n in neg_cues)
            if sim >= 0.45 and cand_neg != rec_neg:
                conflicts.append(fid)
        return conflicts

    def process_candidate(
        self,
        candidate: FactCandidate,
        quality_score: float,
        is_provisional_q: bool,
        groundedness_G: float,
        verification_V: float,
        source_response_id: str,
        source_conversation_id: str,
        feedback_snapshot: dict,
        trace_id: str = "",
    ) -> dict:
        """Evaluate Q > 0.95 nomination + domain-specific hard gates (AC-16..AC-19)."""
        if not self.writes_enabled:
            return {"status": "SKIPPED_WRITES_DISABLED"}

        now = _dt.datetime.now(_dt.timezone.utc).isoformat()
        fact_id = f"fact_{candidate.domain[:3].lower()}_{uuid.uuid4().hex[:10]}"

        # Hard Gate 1: Q > 0.95 nomination check
        if quality_score <= self.Q_NOMINATION_THRESHOLD:
            return {
                "status": "NOT_NOMINATED",
                "reason": f"Q={quality_score:.4f} does not exceed > {self.Q_NOMINATION_THRESHOLD} threshold.",
            }

        # Hard Gate 2: Provenance check
        if not candidate.source_references and not candidate.derivation_trace:
            ev = self.audit_logger.log(
                "PROMOTION_REJECTED",
                {"fact_id": fact_id, "reason": "Missing provenance/source references."},
                trace_id=trace_id,
                session_id=source_conversation_id,
            )
            return {"status": VerificationLifecycle.REJECTED.value, "reason": "Missing provenance", "audit_event_id": ev.event_id}

        # Hard Gate 3: Semantic deduplication
        dup_of = self._find_semantic_duplicate(candidate)
        if dup_of:
            ev = self.audit_logger.log(
                "CANDIDATE_DEDUPLICATED",
                {"statement": candidate.statement, "duplicate_of": dup_of},
                trace_id=trace_id,
                session_id=source_conversation_id,
            )
            return {"status": "DUPLICATE", "duplicate_of": dup_of, "audit_event_id": ev.event_id}

        # Hard Gate 4: Scope/unit-aware contradiction detection
        conflicts = self._detect_conflicts(candidate)
        if conflicts:
            rec = FactRecord(
                fact_id=fact_id,
                domain=candidate.domain,
                canonical_statement=candidate.statement,
                claim_scope=candidate.claim_scope,
                assumptions=candidate.assumptions,
                units=candidate.units,
                validity_period=candidate.validity_period,
                epistemic_state="CONJECTURED",
                lifecycle_status=VerificationLifecycle.REJECTED.value,
                source_response_id=source_response_id,
                source_conversation_id=source_conversation_id,
                source_type=candidate.source_type,
                source_references=candidate.source_references,
                derivation_trace=candidate.derivation_trace,
                groundedness_score=groundedness_G,
                independent_verification_result={"passed": False, "conflicts": conflicts},
                quality_score=quality_score,
                user_feedback_snapshot=feedback_snapshot,
                conflicts_with=conflicts,
                created_at=now,
                last_checked_at=now,
            )
            self.rejected_records[fact_id] = rec
            ev = self.audit_logger.log(
                "PROMOTION_CONFLICT",
                {"fact_id": fact_id, "conflicts_with": conflicts},
                trace_id=trace_id,
                session_id=source_conversation_id,
            )
            rec.audit_event_id = ev.event_id
            return {"status": VerificationLifecycle.REJECTED.value, "conflicts_with": conflicts, "fact_id": fact_id}

        # Domain-specific gate routing (Decision 2)
        if candidate.domain == "GENERALISED":
            if groundedness_G < 0.85 or verification_V < 0.80:
                return {"status": VerificationLifecycle.GENERAL_PENDING_REVIEW.value, "reason": "Automated G/V gate below threshold."}
            rec = FactRecord(
                fact_id=fact_id,
                domain="GENERALISED",
                canonical_statement=candidate.statement,
                claim_scope=candidate.claim_scope,
                assumptions=candidate.assumptions,
                units=candidate.units,
                validity_period=candidate.validity_period,
                epistemic_state="KNOWN_TRUE",
                lifecycle_status=VerificationLifecycle.GENERAL_VERIFIED.value,
                source_response_id=source_response_id,
                source_conversation_id=source_conversation_id,
                source_type=candidate.source_type,
                source_references=candidate.source_references,
                derivation_trace=candidate.derivation_trace,
                groundedness_score=groundedness_G,
                independent_verification_result={"passed": True, "verifier": "automated_general_gate"},
                quality_score=quality_score,
                user_feedback_snapshot=feedback_snapshot,
                created_at=now,
                verified_at=now,
                last_checked_at=now,
            )
            ev = self.audit_logger.log(
                "GENERAL_FACT_AUTO_PROMOTED",
                {"fact_id": fact_id, "quality_score": quality_score, "is_provisional_q": is_provisional_q},
                trace_id=trace_id,
                session_id=source_conversation_id,
            )
            rec.audit_event_id = ev.event_id
            self.general_verified[fact_id] = rec
            self.version_history[fact_id] = [rec.to_dict()]
            return {"status": VerificationLifecycle.GENERAL_VERIFIED.value, "fact": rec.to_dict()}

        # SCIENTIFIC domain: NEVER auto-enters SCIENTIFIC_VERIFIED or Layer 1
        rec = FactRecord(
            fact_id=fact_id,
            domain="SCIENTIFIC",
            canonical_statement=candidate.statement,
            claim_scope=candidate.claim_scope,
            assumptions=candidate.assumptions or ["standard_regime"],
            units=candidate.units,
            validity_period=candidate.validity_period,
            epistemic_state="HYPOTHESISED",
            lifecycle_status=VerificationLifecycle.SCIENTIFIC_PENDING_VERIFICATION.value,
            source_response_id=source_response_id,
            source_conversation_id=source_conversation_id,
            source_type=candidate.source_type,
            source_references=candidate.source_references,
            derivation_trace=candidate.derivation_trace,
            groundedness_score=groundedness_G,
            independent_verification_result={"passed": False, "status": "awaiting_independent_verification"},
            quality_score=quality_score,
            user_feedback_snapshot=feedback_snapshot,
            created_at=now,
            verified_at=None,
            last_checked_at=now,
        )
        ev = self.audit_logger.log(
            "SCIENTIFIC_FACT_NOMINATED_PENDING",
            {"fact_id": fact_id, "quality_score": quality_score},
            trace_id=trace_id,
            session_id=source_conversation_id,
        )
        rec.audit_event_id = ev.event_id
        self.scientific_pending[fact_id] = rec
        self.version_history[fact_id] = [rec.to_dict()]
        return {"status": VerificationLifecycle.SCIENTIFIC_PENDING_VERIFICATION.value, "fact": rec.to_dict()}

    def verify_pending_scientific_fact(
        self,
        fact_id: str,
        verifier_id: str,
        passed: bool,
        verification_notes: str = "",
        trace_id: str = "",
    ) -> dict:
        """Independent verification pass required before SCIENTIFIC_VERIFIED (AC-18)."""
        if fact_id not in self.scientific_pending:
            raise KeyError(f"Scientific fact {fact_id!r} is not in SCIENTIFIC_PENDING_VERIFICATION.")
        rec = self.scientific_pending.pop(fact_id)
        now = _dt.datetime.now(_dt.timezone.utc).isoformat()
        rec.record_version += 1
        rec.last_checked_at = now
        rec.independent_verification_result = {
            "passed": passed,
            "verifier_id": verifier_id,
            "notes": verification_notes,
            "verified_at": now,
        }
        if passed:
            rec.lifecycle_status = VerificationLifecycle.SCIENTIFIC_VERIFIED.value
            rec.epistemic_state = "KNOWN_TRUE"
            rec.verified_at = now
            self.scientific_verified[fact_id] = rec
            ev = self.audit_logger.log(
                "SCIENTIFIC_FACT_VERIFIED",
                {"fact_id": fact_id, "verifier_id": verifier_id, "version": rec.record_version},
                trace_id=trace_id,
                session_id=rec.source_conversation_id,
            )
            rec.audit_event_id = ev.event_id
        else:
            rec.lifecycle_status = VerificationLifecycle.REJECTED.value
            self.rejected_records[fact_id] = rec
            ev = self.audit_logger.log(
                "SCIENTIFIC_FACT_REJECTED",
                {"fact_id": fact_id, "verifier_id": verifier_id, "notes": verification_notes},
                trace_id=trace_id,
                session_id=rec.source_conversation_id,
            )
            rec.audit_event_id = ev.event_id
        self.version_history.setdefault(fact_id, []).append(rec.to_dict())
        return rec.to_dict()

    def rollback_promotion(self, fact_id: str, reason: str, trace_id: str = "") -> dict:
        """Reversible rollback of a Layer 2 promotion (AC-22)."""
        rec = (
            self.scientific_verified.pop(fact_id, None)
            or self.general_verified.pop(fact_id, None)
            or self.scientific_pending.pop(fact_id, None)
        )
        if rec is None:
            raise KeyError(f"Fact {fact_id!r} not found in Layer 2 stores.")
        now = _dt.datetime.now(_dt.timezone.utc).isoformat()
        rec.record_version += 1
        rec.last_checked_at = now
        rec.lifecycle_status = VerificationLifecycle.SUPERSEDED.value
        self.rejected_records[fact_id] = rec
        ev = self.audit_logger.log(
            "PROMOTION_ROLLED_BACK",
            {"fact_id": fact_id, "reason": reason, "version": rec.record_version},
            trace_id=trace_id,
            session_id=rec.source_conversation_id,
        )
        rec.audit_event_id = ev.event_id
        self.version_history.setdefault(fact_id, []).append(rec.to_dict())
        return rec.to_dict()

    def get_snapshot(self) -> dict:
        return {
            "layer1_integrity": LAYER1_STORE.verify_integrity(),
            "layer2a_scientific_verified": [r.to_dict() for r in self.scientific_verified.values()],
            "layer2a_scientific_pending": [r.to_dict() for r in self.scientific_pending.values()],
            "layer2b_general_verified": [r.to_dict() for r in self.general_verified.values()],
            "rejected_or_superseded": [r.to_dict() for r in self.rejected_records.values()],
        }

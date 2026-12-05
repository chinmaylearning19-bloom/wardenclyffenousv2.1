"""
conversation_manager.py — Shared Conversation Orchestrator & Four-Plane Pipeline

Coordinates all four architectural planes (PRD Section 4.1 & 10):
  1. Control & Orchestration Plane (classifier, MIXED decomposition, Epistemic Clock, Dual Router)
  2. Inference & Computation Plane (PhysicsSymbolicAdapter, HydrogenModelAdapter, ResponsePolicy)
  3. Three-Layer Knowledge & Dual-Track Memory Plane (Layer 1 RO, Layer 2A/2B, Layer 3 SessionKG, isolated memories)
  4. Verification, Feedback & Knowledge Curation Plane (G, V, O/A/U -> Q, isolated rewards, promotion gates, AuditLogger)
"""
from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from nous_v21.audit_logger import AuditLogger
from nous_v21.domain_classifier import DomainClassification, classify_request
from nous_v21.dual_track_router import DualTrackRouter, RouteDecision
from nous_v21.epistemic_clock import EpistemicClockHeuristic
from nous_v21.feedback_manager import FeedbackManager
from nous_v21.groundedness_verifier import verify_response
from nous_v21.hydrogen_model_adapter import HydrogenModelAdapter, select_thinking_level
from nous_v21.knowledge_promotion import KnowledgeCurationManager, extract_atomic_candidates
from nous_v21.layer1_theorems import LAYER1_STORE, get_all_facts_summary, ground_check
from nous_v21.legacy_router import ROUTE_HYBRID, ROUTE_LLM, ROUTE_SYMBOLIC
from nous_v21.memory_stores import GeneralisedMemoryStore, ScientificMemoryStore
from nous_v21.physics_symbolic_adapter import PhysicsSymbolicAdapter
from nous_v21.response_policy import (
    build_generalised_system_instruction,
    build_scientific_system_instruction,
    format_symbolic_feynman_response,
    merge_mixed_responses,
    resolve_feynman_level,
)
from nous_v21.session_kg import Anomaly, KGNode, SessionKG, Triple


@dataclass
class HandoffContext:
    session_id: str
    prior_track: str | None
    next_track: str
    prior_arm: str | None
    next_arm: str
    carried_equations: list[str] = field(default_factory=list)
    carried_feynman_level: int = 2
    carried_subject: str = ""
    mode_transition_noted: bool = False


class WardenclyffeOrchestrator:
    """Single user-facing orchestrator over dual isolated reasoning & memory tracks."""

    def __init__(self, state_dir: str | None = None, client: Any = None):
        self.session_id = f"sess_{uuid.uuid4().hex[:10]}"
        self.state_dir = state_dir
        sci_file = os.path.join(state_dir, "scientific_router_state.json") if state_dir else None
        gen_file = os.path.join(state_dir, "general_router_state.json") if state_dir else None
        audit_file = os.path.join(state_dir, "audit_log.jsonl") if state_dir else None

        self.audit_logger = AuditLogger(log_file=audit_file)
        self.router = DualTrackRouter(sci_state_file=sci_file, gen_state_file=gen_file, shadow_mode=True)
        self.clock = EpistemicClockHeuristic()
        self.physics_adapter = PhysicsSymbolicAdapter()
        self.hydrogen = HydrogenModelAdapter(client=client)
        self.sci_memory = ScientificMemoryStore()
        self.gen_memory = GeneralisedMemoryStore()
        self.session_kg = SessionKG()
        self.feedback = FeedbackManager(self.router)
        self.curation = KnowledgeCurationManager(self.audit_logger)

        self.last_domain: str | None = None
        self.last_arm: str | None = None
        self.turn_timeline: list[dict] = []

    def prepare_handoff(self, next_track: str, next_arm: str, feynman_level: int) -> HandoffContext:
        if next_track == "SCIENTIFIC":
            ctx = self.sci_memory.retrieve_context()
            return HandoffContext(
                session_id=self.session_id,
                prior_track=self.last_domain,
                next_track=next_track,
                prior_arm=self.last_arm,
                next_arm=next_arm,
                carried_equations=ctx["equations"],
                carried_feynman_level=feynman_level,
                carried_subject=ctx["last_subject"],
                mode_transition_noted=(self.last_arm is not None and self.last_arm != next_arm),
            )
        ctx = self.gen_memory.retrieve_context()
        return HandoffContext(
            session_id=self.session_id,
            prior_track=self.last_domain,
            next_track=next_track,
            prior_arm=self.last_arm,
            next_arm=next_arm,
            carried_feynman_level=feynman_level,
            carried_subject=ctx["last_subject"],
            mode_transition_noted=(self.last_arm is not None and self.last_arm != next_arm),
        )

    def _execute_single_track(
        self,
        sub_id: str,
        query: str,
        track: str,
        complexity: str,
        requires_symbolic: bool,
        requires_evidence: bool,
        feynman_level: int,
        trace_id: str,
        request_id: str,
        is_uncertain_conservative: bool = False,
    ) -> dict[str, Any]:
        # Scoped retrieval strictly within matching track
        kb_hits = self.curation.retrieve_verified(query, track=track, limit=3)
        sym_hits = ground_check(query) if track == "SCIENTIFIC" else []
        epistemic_energy = self.clock.base_energy + (0.4 if complexity != "routine" else 0.1)

        route_decision: RouteDecision = self.router.route_request(
            query=query,
            track=track,
            complexity=complexity,
            requires_symbolic_computation=requires_symbolic,
            requires_external_evidence=requires_evidence,
            epistemic_energy=epistemic_energy,
            has_symbolic_coverage=bool(sym_hits),
            has_verified_general_fact=bool(kb_hits),
            is_uncertain_conservative=is_uncertain_conservative,
        )

        handoff = self.prepare_handoff(track, route_decision.arm_name, feynman_level)
        thinking_level = select_thinking_level(track, complexity, epistemic_energy=epistemic_energy)

        facts_used: list[str] = []
        det_traces: list[dict] = []
        model_meta: dict[str, Any] = {
            "model_id": self.hydrogen.active_model_id,
            "thinking_level": thinking_level,
            "api_surface": "deterministic-symbolic",
            "sdk_version": "n/a",
            "thought_signatures_count": 0,
            "fallback_used": False,
        }

        if track == "SCIENTIFIC":
            sym_res = self.physics_adapter.run_symbolic_scientific(
                query,
                self.session_kg,
                {"bisociation_active": epistemic_energy < 0.2, "inference_mode": "STANDARD_INFERENCE"},
            )
            facts_used = list(sym_res["facts_used"])
            det_traces = list(sym_res["deterministic_traces"])
            symbolic_text = format_symbolic_feynman_response(sym_res, feynman_level)

            if route_decision.arm == ROUTE_SYMBOLIC and sym_res["sufficient"]:
                draft_text = symbolic_text
            else:
                sci_ctx = self.sci_memory.retrieve_context()
                sys_inst = build_scientific_system_instruction(feynman_level, get_all_facts_summary(), route_decision.policy_path)
                prompt = (
                    f"User Scientific Request: {query}\n"
                    f"Carried Scientific Equations: {sci_ctx['equations']}\n"
                    f"Verified Layer 2A Facts: {[h['canonical_statement'] for h in kb_hits]}\n"
                    f"Deterministic Core Grounding:\n{symbolic_text or 'No direct Layer 1 theorem matched; label hypotheses explicitly.'}"
                )

                def _sci_fallback() -> str:
                    if symbolic_text:
                        return symbolic_text
                    return (
                        f"**Scientific Track (Feynman Level {feynman_level} — Deterministic Fallback)**\n"
                        f"- **Scope & Assumption:** Offline deterministic mode active (configure a live `GEMINI_API_KEY` for `gemini-4-hydrogen` synthesis).\n"
                        f"- **Epistemic Status:** `HYPOTHESISED` — no direct Layer 1 theorem matched `{query[:80]}`; use one of the 14 protected theorems or run a `kepler`/`pendulum`/`collision` simulation."
                    )

                h_resp = self.hydrogen.generate(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    thinking_level=thinking_level,
                    fallback_fn=_sci_fallback,
                )
                draft_text = h_resp.text
                if symbolic_text and h_resp.fallback_used is False and facts_used:
                    draft_text = f"{draft_text}\n\n---\n{symbolic_text}"
                model_meta = {
                    "model_id": h_resp.model_id,
                    "thinking_level": h_resp.thinking_level,
                    "api_surface": h_resp.api_surface,
                    "sdk_version": h_resp.sdk_version,
                    "thought_signatures_count": len(h_resp.thought_signatures),
                    "fallback_used": h_resp.fallback_used,
                    "continuations": h_resp.continuations,
                }
        else:
            # GENERALISED track
            if route_decision.arm == ROUTE_SYMBOLIC and kb_hits:
                draft_text = f"{kb_hits[0]['canonical_statement']} (Verified general record `{kb_hits[0]['fact_id']}`)"
                facts_used = [kb_hits[0]["fact_id"]]
            else:
                gen_ctx = self.gen_memory.retrieve_context()
                sys_inst = build_generalised_system_instruction(route_decision.policy_path)
                prompt = (
                    f"User General Request: {query}\n"
                    f"Active Tasks / Context: {gen_ctx['active_tasks']}\n"
                    f"Verified General Facts: {[h['canonical_statement'] for h in kb_hits]}"
                )

                def _gen_fallback() -> str:
                    if kb_hits:
                        return kb_hits[0]["canonical_statement"]
                    return (
                        f"Plain-English response (offline mode): Your request (`{query[:80]}`) was routed via "
                        f"`{route_decision.policy_path}`. Set a live `GEMINI_API_KEY` in `.env` to enable `gemini-4-hydrogen` generation."
                    )

                h_resp = self.hydrogen.generate(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    thinking_level=thinking_level,
                    fallback_fn=_gen_fallback,
                )
                draft_text = h_resp.text
                model_meta = {
                    "model_id": h_resp.model_id,
                    "thinking_level": h_resp.thinking_level,
                    "api_surface": h_resp.api_surface,
                    "sdk_version": h_resp.sdk_version,
                    "thought_signatures_count": len(h_resp.thought_signatures),
                    "fallback_used": h_resp.fallback_used,
                    "continuations": h_resp.continuations,
                }

        verif = verify_response(
            draft_text=draft_text,
            track=track,
            policy_path=route_decision.policy_path,
            facts_used=facts_used,
            deterministic_traces=det_traces,
            verified_kb_hits=kb_hits,
        )

        # Write strictly to matching memory track ONLY
        if track == "SCIENTIFIC":
            eqs = [LAYER1_STORE.get(fid).equation_latex for fid in facts_used if LAYER1_STORE.get(fid)]
            self.sci_memory.record_turn(
                request_id=request_id,
                role="user",
                content=query,
                track="SCIENTIFIC",
                feynman_level=feynman_level,
            )
            self.sci_memory.record_turn(
                request_id=request_id,
                role="assistant",
                content=draft_text,
                track="SCIENTIFIC",
                equations=eqs,
                theorem_refs=facts_used,
                feynman_level=feynman_level,
            )
            # Record session trace in SessionKG (Layer 3)
            self.session_kg.add_node(KGNode(id=request_id, type="Query", name=query[:60]))
            for fid in facts_used:
                self.session_kg.add_triple(
                    Triple(subject=request_id, predicate="GROUNDED_BY", obj=fid, confidence=1.0, epistemic="KNOWN_TRUE", source="Layer1")
                )
        else:
            self.gen_memory.record_turn(request_id=request_id, role="user", content=query, track="GENERALISED", active_task=query[:80])
            self.gen_memory.record_turn(request_id=request_id, role="assistant", content=draft_text, track="GENERALISED")

        return {
            "sub_id": sub_id,
            "track": track,
            "arm": route_decision.arm,
            "arm_name": route_decision.arm_name,
            "policy_path": route_decision.policy_path,
            "route_decision": route_decision.to_dict(),
            "feynman_level": feynman_level if track == "SCIENTIFIC" else None,
            "text": draft_text,
            "facts_used": facts_used,
            "deterministic_traces": det_traces,
            "verification": verif.to_dict(),
            "model_telemetry": model_meta,
            "handoff": {
                "prior_track": handoff.prior_track,
                "next_track": handoff.next_track,
                "prior_arm": handoff.prior_arm,
                "next_arm": handoff.next_arm,
                "mode_transition_noted": handoff.mode_transition_noted,
            },
        }

    def handle_request(self, query: str, requested_feynman_level: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:10]}"
        response_id = f"resp_{uuid.uuid4().hex[:10]}"
        trace_id = f"trc_{uuid.uuid4().hex[:12]}"

        shared_ctx = {
            "last_domain": self.last_domain,
            "last_subject": self.sci_memory.last_subject if self.last_domain == "SCIENTIFIC" else self.gen_memory.last_subject,
            "last_subtopics": self.sci_memory.last_subtopics,
        }
        classification: DomainClassification = classify_request(query, shared_context=shared_ctx)
        feynman_level = resolve_feynman_level(
            requested_feynman_level,
            query,
            session_level=self.sci_memory.preferred_feynman_level,
        )

        self.audit_logger.log(
            "REQUEST_CLASSIFIED",
            classification.to_dict(),
            trace_id=trace_id,
            session_id=self.session_id,
            request_id=request_id,
        )

        # UNCERTAIN handling: ask 1 focused clarification if ambiguity materially alters answer
        if classification.domain == "UNCERTAIN" and classification.clarification_question:
            physics_state = self.clock.evaluate(query, ROUTE_HYBRID, 0.75, self.session_kg.metrics(), domain="SCIENTIFIC")
            q_rec = self.feedback.register_response(
                response_id=response_id,
                request_id=request_id,
                session_id=self.session_id,
                domain="UNCERTAIN",
                track="SCIENTIFIC",
                arm=ROUTE_HYBRID,
                policy_path="UNCERTAIN_CLARIFICATION",
                model_id="policy-clarification",
                G=0.90,
                V=0.90,
                emit_initial_reward=False,
            )
            return {
                "request_id": request_id,
                "response_id": response_id,
                "session_id": self.session_id,
                "trace_id": trace_id,
                "classification": classification.to_dict(),
                "summary": classification.clarification_question,
                "route": "UNCERTAIN_CLARIFY",
                "policy_path": "UNCERTAIN_CLARIFICATION",
                "feynman_level": feynman_level,
                "physics": physics_state,
                "verification": {"groundedness_G": 0.90, "verification_V": 0.90, "passed_verification": True, "warnings": [], "contradictions": []},
                "quality": q_rec.to_dict(),
                "route_stats": self.router.get_all_stats(),
                "kg_stats": self.session_kg.metrics(),
                "promotion_events": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        sub_results: list[dict] = []
        if classification.domain == "MIXED" and classification.decomposition:
            for subq in classification.decomposition:
                sub_res = self._execute_single_track(
                    sub_id=subq.sub_id,
                    query=subq.text,
                    track=subq.domain,
                    complexity=classification.complexity,
                    requires_symbolic=(subq.domain == "SCIENTIFIC" and classification.requires_symbolic_computation),
                    requires_evidence=classification.requires_external_evidence,
                    feynman_level=feynman_level,
                    trace_id=trace_id,
                    request_id=request_id,
                )
                sub_results.append(sub_res)

            merged = merge_mixed_responses(sub_results)
            final_text = merged["merged_text"]
            avg_G = sum(r["verification"]["groundedness_G"] for r in sub_results) / len(sub_results)
            avg_V = sum(r["verification"]["verification_V"] for r in sub_results) / len(sub_results)
            primary_res = sub_results[0]
            self.last_domain = "MIXED"
            self.last_arm = primary_res["arm_name"]
        else:
            track = "SCIENTIFIC" if classification.domain == "SCIENTIFIC" else "GENERALISED"
            single = self._execute_single_track(
                sub_id="main",
                query=query,
                track=track,
                complexity=classification.complexity,
                requires_symbolic=classification.requires_symbolic_computation,
                requires_evidence=classification.requires_external_evidence,
                feynman_level=feynman_level,
                trace_id=trace_id,
                request_id=request_id,
            )
            sub_results.append(single)
            merged = None
            final_text = single["text"]
            avg_G = single["verification"]["groundedness_G"]
            avg_V = single["verification"]["verification_V"]
            primary_res = single
            self.last_domain = track
            self.last_arm = single["arm_name"]

        # Update Epistemic Clock heuristic
        physics_state = self.clock.evaluate(
            query=query,
            router_arm=primary_res["arm"],
            groundedness=avg_G,
            kg_metrics=self.session_kg.metrics(),
            domain=primary_res["track"],
        )

        # Register quality & emit isolated domain reward(s)
        q_records = []
        for sr in sub_results:
            qr = self.feedback.register_response(
                response_id=response_id if len(sub_results) == 1 else f"{response_id}_{sr['sub_id']}",
                request_id=request_id,
                session_id=self.session_id,
                domain=classification.domain,
                track=sr["track"],
                arm=sr["arm"],
                policy_path=sr["policy_path"],
                model_id=sr["model_telemetry"]["model_id"],
                G=sr["verification"]["groundedness_G"],
                V=sr["verification"]["verification_V"],
            )
            q_records.append((sr, qr))

        # Keep primary response_id mapped in feedback ledger for UI feedback submission
        if len(sub_results) > 1:
            primary_qr = self.feedback.register_response(
                response_id=response_id,
                request_id=request_id,
                session_id=self.session_id,
                domain=classification.domain,
                track=primary_res["track"],
                arm=primary_res["arm"],
                policy_path="MIXED_MERGED",
                model_id=primary_res["model_telemetry"]["model_id"],
                G=avg_G,
                V=avg_V,
                emit_initial_reward=False,
            )
        else:
            primary_qr = q_records[0][1]

        # Run Candidate Knowledge Extraction & Gated Promotion
        promotion_events = []
        for sr, qr in q_records:
            candidates = extract_atomic_candidates(
                response_text=sr["text"],
                domain=sr["track"],
                source_references=sr["facts_used"] or [sr["policy_path"]],
                derivation_trace=str(sr["deterministic_traces"][0]) if sr["deterministic_traces"] else "",
            )
            q_eff = qr.Q_final if qr.Q_final is not None else qr.Q_provisional
            for cand in candidates:
                prom = self.curation.process_candidate(
                    candidate=cand,
                    quality_score=q_eff,
                    is_provisional_q=qr.is_provisional,
                    groundedness_G=sr["verification"]["groundedness_G"],
                    verification_V=sr["verification"]["verification_V"],
                    source_response_id=response_id,
                    source_conversation_id=self.session_id,
                    feedback_snapshot={"O": qr.O, "A": qr.A, "U": qr.U},
                    trace_id=trace_id,
                )
                promotion_events.append(prom)

        self.audit_logger.log(
            "TURN_COMPLETED",
            {
                "response_id": response_id,
                "domain": classification.domain,
                "policy_path": primary_res["policy_path"],
                "model_telemetry": primary_res["model_telemetry"],
                "G": round(avg_G, 4),
                "V": round(avg_V, 4),
                "Q_provisional": primary_qr.Q_provisional,
            },
            trace_id=trace_id,
            session_id=self.session_id,
            request_id=request_id,
        )

        response_payload = {
            "request_id": request_id,
            "response_id": response_id,
            "session_id": self.session_id,
            "trace_id": trace_id,
            "classification": classification.to_dict(),
            "summary": final_text,
            "route": primary_res["arm_name"],
            "policy_path": primary_res["policy_path"] if not merged else "MIXED_CONSISTENCY_MERGED",
            "feynman_level": feynman_level if primary_res["track"] == "SCIENTIFIC" or classification.domain == "MIXED" else None,
            "sub_results": [
                {
                    "sub_id": r["sub_id"],
                    "track": r["track"],
                    "policy_path": r["policy_path"],
                    "facts_used": r["facts_used"],
                    "verification": r["verification"],
                }
                for r in sub_results
            ],
            "mixed_merge": merged,
            "facts_used": primary_res["facts_used"],
            "physics": physics_state,
            "verification": primary_res["verification"],
            "quality": primary_qr.to_dict(),
            "model_telemetry": primary_res["model_telemetry"],
            "route_stats": self.router.get_all_stats(),
            "kg_stats": self.session_kg.metrics(),
            "promotion_events": promotion_events,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self.turn_timeline.append({"request_id": request_id, "response_id": response_id, "domain": classification.domain})
        return response_payload

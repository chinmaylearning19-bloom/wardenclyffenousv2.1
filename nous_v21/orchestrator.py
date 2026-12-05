"""
orchestrator.py — Simplified Wardenclyffe NOUS v2.1 Conversation Orchestrator

Implements the core PRD pipeline without bloated layers:
  1. Domain Classifier: SCIENTIFIC | GENERALISED | MIXED | UNCERTAIN
  2. Separated Scientific & Generalised Memory Stores
  3. Isolated Scientific & Generalised Thompson Sampling Routers (SYMBOLIC | HYBRID | LLM)
  4. Gemini 4 Hydrogen Adapter (`thinking_level` LOW/MEDIUM/HIGH/XHIGH)
  5. Feynman Style (Levels 1-4, Scientific queries only) vs. Plain English (Generalised)
  6. Automated Groundedness Check + Optional 1-5 Feedback -> Isolated Router Update
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from nous_v21.domain_classifier import DomainClassification, classify_request
from nous_v21.dual_track_router import DualTrackRouter, RouteDecision
from nous_v21.groundedness_verifier import verify_response
from nous_v21.hydrogen_model_adapter import HydrogenModelAdapter, select_thinking_level
from nous_v21.legacy_router import ROUTE_HYBRID, ROUTE_SYMBOLIC
from nous_v21.memory_stores import GeneralisedMemoryStore, ScientificMemoryStore
from nous_v21.response_policy import (
    build_generalised_system_instruction,
    build_scientific_system_instruction,
    format_symbolic_feynman_response,
    merge_mixed_responses,
    resolve_feynman_level,
)
from nous_v21.symbolic_facts import (
    SYMBOLIC_FACTS,
    execute_physics_calculator,
    get_all_facts_summary,
    ground_check,
)


@dataclass
class TurnQuality:
    response_id: str
    track: str
    arm: int
    G: float
    V: float
    O: int | None = None
    A: int | None = None
    U: int | None = None
    Q_provisional: float = 0.0
    Q_final: float | None = None
    is_provisional: bool = True

    def to_dict(self) -> dict:
        return {
            "response_id": self.response_id,
            "track": self.track,
            "G": round(self.G, 4),
            "V": round(self.V, 4),
            "O": self.O,
            "A": self.A,
            "U": self.U,
            "Q_provisional": round(self.Q_provisional, 4),
            "Q_final": round(self.Q_final, 4) if self.Q_final is not None else None,
            "is_provisional": self.is_provisional,
        }


class WardenclyffeOrchestrator:
    """Clean dual-track conversational orchestrator for Wardenclyffe NOUS v2.1."""

    def __init__(self, state_dir: str | None = None, client: Any = None):
        import os

        self.session_id = f"sess_{uuid.uuid4().hex[:10]}"
        sci_file = os.path.join(state_dir, "scientific_router_state.json") if state_dir else None
        gen_file = os.path.join(state_dir, "general_router_state.json") if state_dir else None

        self.router = DualTrackRouter(sci_state_file=sci_file, gen_state_file=gen_file, shadow_mode=True)
        self.hydrogen = HydrogenModelAdapter(client=client)
        self.sci_memory = ScientificMemoryStore()
        self.gen_memory = GeneralisedMemoryStore()
        self.quality_ledger: dict[str, TurnQuality] = {}
        self.last_domain: str | None = None

    def _run_track(
        self,
        sub_id: str,
        query: str,
        track: str,
        complexity: str,
        requires_symbolic: bool,
        requires_evidence: bool,
        feynman_level: int,
        request_id: str,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        sym_hits = ground_check(query) if track == "SCIENTIFIC" else []
        calc_trace = execute_physics_calculator(query) if track == "SCIENTIFIC" else None
        has_symbolic = bool(sym_hits or calc_trace)

        route_decision: RouteDecision = self.router.route_request(
            query=query,
            track=track,
            complexity=complexity,
            requires_symbolic_computation=requires_symbolic,
            requires_external_evidence=requires_evidence,
            epistemic_energy=0.25 if complexity == "routine" else 0.65,
            has_symbolic_coverage=has_symbolic,
        )

        thinking_level = select_thinking_level(track, complexity)
        facts_used = [h["fact_id"] for h in sym_hits[:3]]
        theorem_records = [SYMBOLIC_FACTS[fid] for fid in facts_used if fid in SYMBOLIC_FACTS]
        symbolic_text = format_symbolic_feynman_response(theorem_records, calc_trace, feynman_level) if track == "SCIENTIFIC" else ""

        llm_failed = False
        llm_error = ""
        model_telemetry = {
            "model_id": self.hydrogen.active_model_id,
            "thinking_level": thinking_level,
            "api_surface": "symbolic-engine",
            "fallback_used": False,
        }

        # Pure symbolic shortcut ONLY when route is SYMBOLIC and we have theorem/calc coverage
        if track == "SCIENTIFIC" and route_decision.arm == ROUTE_SYMBOLIC and has_symbolic:
            final_text = symbolic_text
        else:
            if track == "SCIENTIFIC":
                ctx = self.sci_memory.retrieve_context()
                sys_inst = build_scientific_system_instruction(feynman_level, get_all_facts_summary(), route_decision.policy_path)
                history_snip = "\n".join(f"{t['role']}: {t['content']}" for t in ctx["recent_turns"])
                prompt = (
                    f"Recent Scientific Conversation:\n{history_snip or '(new thread)'}\n\n"
                    f"User Scientific Query: {query}\n"
                    f"Deterministic Symbolic Context:\n{symbolic_text or '(none directly matched)'}"
                )

                def _sci_fallback(err: str) -> str:
                    if symbolic_text:
                        return f"{symbolic_text}\n\n*(Note: Gemini 4 Hydrogen unavailable — {err})*"
                    return (
                        f"Could not reach Gemini 4 Hydrogen LLM: {err}\n\n"
                        f"Please provide a valid Gemini Hydrogen API key in the Settings button above (or set `GEMINI_API_KEY` in Vercel / `.env`)."
                    )

                h_resp = self.hydrogen.generate(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    thinking_level=thinking_level,
                    api_key_override=api_key_override,
                    fallback_fn=_sci_fallback,
                )
            else:
                ctx = self.gen_memory.retrieve_context()
                sys_inst = build_generalised_system_instruction(route_decision.policy_path)
                history_snip = "\n".join(f"{t['role']}: {t['content']}" for t in ctx["recent_turns"])
                prompt = (
                    f"Recent Conversation:\n{history_snip or '(new thread)'}\n\n"
                    f"User Request: {query}"
                )

                def _gen_fallback(err: str) -> str:
                    return (
                        f"Could not reach Gemini 4 Hydrogen LLM: {err}\n\n"
                        f"Click **Set API Key** at the top right (or add `GEMINI_API_KEY` in Vercel / `.env`) to enable live responses."
                    )

                h_resp = self.hydrogen.generate(
                    prompt=prompt,
                    system_instruction=sys_inst,
                    thinking_level=thinking_level,
                    api_key_override=api_key_override,
                    fallback_fn=_gen_fallback,
                )

            final_text = h_resp.text
            llm_failed = h_resp.fallback_used
            llm_error = h_resp.fallback_reason
            model_telemetry = {
                "model_id": h_resp.model_id,
                "thinking_level": h_resp.thinking_level,
                "api_surface": h_resp.api_surface,
                "fallback_used": h_resp.fallback_used,
                "continuations": h_resp.continuations,
            }

        verif = verify_response(
            draft_text=final_text,
            track=track,
            policy_path=route_decision.policy_path,
            facts_used=facts_used,
            calc_trace=calc_trace,
            llm_failed=llm_failed,
        )

        # Write strictly to the matching domain memory store
        if track == "SCIENTIFIC":
            eqs = [r.equation_latex for r in theorem_records]
            self.sci_memory.record_turn(request_id, "user", query, track="SCIENTIFIC", feynman_level=feynman_level)
            self.sci_memory.record_turn(request_id, "assistant", final_text, track="SCIENTIFIC", equations=eqs, theorem_refs=facts_used, feynman_level=feynman_level)
        else:
            self.gen_memory.record_turn(request_id, "user", query, track="GENERALISED", active_task=query[:80])
            self.gen_memory.record_turn(request_id, "assistant", final_text, track="GENERALISED")

        return {
            "sub_id": sub_id,
            "track": track,
            "arm": route_decision.arm,
            "arm_name": route_decision.arm_name,
            "policy_path": route_decision.policy_path,
            "feynman_level": feynman_level if track == "SCIENTIFIC" else None,
            "text": final_text,
            "facts_used": facts_used,
            "verification": verif.to_dict(),
            "model_telemetry": model_telemetry,
            "llm_failed": llm_failed,
            "llm_error": llm_error,
        }

    def handle_request(
        self,
        query: str,
        requested_feynman_level: int | None = None,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:10]}"
        response_id = f"resp_{uuid.uuid4().hex[:10]}"

        classification: DomainClassification = classify_request(
            query,
            shared_context={"last_domain": self.last_domain},
        )
        feynman_level = resolve_feynman_level(
            requested_feynman_level,
            query,
            session_level=self.sci_memory.preferred_feynman_level,
        )

        # UNCERTAIN: ask 1 focused clarifying question instead of guessing
        if classification.domain == "UNCERTAIN" and classification.clarification_question:
            tq = TurnQuality(response_id=response_id, track="SCIENTIFIC", arm=ROUTE_HYBRID, G=0.9, V=0.9, Q_provisional=0.9)
            self.quality_ledger[response_id] = tq
            return {
                "request_id": request_id,
                "response_id": response_id,
                "classification": classification.to_dict(),
                "summary": classification.clarification_question,
                "policy_path": "UNCERTAIN_CLARIFY",
                "feynman_level": None,
                "feynman_applies": False,
                "verification": {"groundedness_G": 0.9, "verification_V": 0.9, "passed_verification": True},
                "quality": tq.to_dict(),
                "model_telemetry": {"model_id": self.hydrogen.active_model_id, "thinking_level": "HIGH", "fallback_used": False},
                "route_stats": self.router.get_all_stats(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        sub_results: list[dict] = []
        if classification.domain == "MIXED" and classification.decomposition:
            for subq in classification.decomposition:
                sub_results.append(
                    self._run_track(
                        sub_id=subq.sub_id,
                        query=subq.text,
                        track=subq.domain,
                        complexity=classification.complexity,
                        requires_symbolic=(subq.domain == "SCIENTIFIC" and classification.requires_symbolic_computation),
                        requires_evidence=classification.requires_external_evidence,
                        feynman_level=feynman_level,
                        request_id=request_id,
                        api_key_override=api_key_override,
                    )
                )
            merged = merge_mixed_responses(sub_results)
            final_text = merged["merged_text"]
            policy_path = "MIXED_DUAL_TRACK"
            primary = sub_results[0]
            self.last_domain = "MIXED"
        else:
            track = "SCIENTIFIC" if classification.domain == "SCIENTIFIC" else "GENERALISED"
            single = self._run_track(
                sub_id="main",
                query=query,
                track=track,
                complexity=classification.complexity,
                requires_symbolic=classification.requires_symbolic_computation,
                requires_evidence=classification.requires_external_evidence,
                feynman_level=feynman_level,
                request_id=request_id,
                api_key_override=api_key_override,
            )
            sub_results.append(single)
            final_text = single["text"]
            policy_path = single["policy_path"]
            primary = single
            self.last_domain = track

        avg_G = sum(r["verification"]["groundedness_G"] for r in sub_results) / len(sub_results)
        avg_V = sum(r["verification"]["verification_V"] for r in sub_results) / len(sub_results)
        q_prov = (0.30 * avg_G + 0.25 * avg_V) / 0.55

        # Update ONLY matching domain router(s), and do not reward failed LLM calls
        for sr in sub_results:
            if not sr["llm_failed"]:
                g = sr["verification"]["groundedness_G"]
                v = sr["verification"]["verification_V"]
                reward = min(g, v) if (g < 0.7 or v < 0.7) else (0.55 * g + 0.45 * v)
                self.router.update_reward(sr["track"], sr["arm"], reward)

        tq = TurnQuality(
            response_id=response_id,
            track=primary["track"],
            arm=primary["arm"],
            G=avg_G,
            V=avg_V,
            Q_provisional=q_prov,
        )
        self.quality_ledger[response_id] = tq

        feynman_applies = classification.domain in ("SCIENTIFIC", "MIXED")
        return {
            "request_id": request_id,
            "response_id": response_id,
            "classification": classification.to_dict(),
            "summary": final_text,
            "policy_path": policy_path,
            "feynman_level": feynman_level if feynman_applies else None,
            "feynman_applies": feynman_applies,
            "facts_used": primary["facts_used"],
            "verification": primary["verification"],
            "quality": tq.to_dict(),
            "model_telemetry": primary["model_telemetry"],
            "llm_error": primary["llm_error"],
            "route_stats": self.router.get_all_stats(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def record_feedback(
        self,
        response_id: str,
        originality: int | None = None,
        articulation: int | None = None,
        perceived_accuracy: int | None = None,
    ) -> TurnQuality:
        if response_id not in self.quality_ledger:
            raise KeyError(f"Unknown response_id: {response_id}")
        tq = self.quality_ledger[response_id]

        def _norm(val: int | None) -> float | None:
            if val is None:
                return None
            iv = int(val)
            if iv < 1 or iv > 5:
                raise ValueError("Ratings must be between 1 and 5.")
            return (iv - 1) / 4.0

        if originality is not None:
            _norm(originality)
            tq.O = int(originality)
        if articulation is not None:
            _norm(articulation)
            tq.A = int(articulation)
        if perceived_accuracy is not None:
            _norm(perceived_accuracy)
            tq.U = int(perceived_accuracy)

        on, an, un = _norm(tq.O), _norm(tq.A), _norm(tq.U)
        if on is not None and an is not None and un is not None:
            tq.Q_final = round(0.30 * tq.G + 0.15 * on + 0.15 * an + 0.15 * un + 0.25 * tq.V, 4)
            tq.is_provisional = False
            reward = tq.Q_final if (tq.G >= 0.7 and tq.V >= 0.7) else min(tq.G, tq.V)
        else:
            num = 0.30 * tq.G + 0.25 * tq.V
            den = 0.55
            for n in (on, an, un):
                if n is not None:
                    num += 0.15 * n
                    den += 0.15
            tq.Q_provisional = round(num / den, 4)
            tq.Q_final = None
            tq.is_provisional = True
            reward = tq.Q_provisional if (tq.G >= 0.7 and tq.V >= 0.7) else min(tq.G, tq.V)

        self.router.update_reward(tq.track, tq.arm, reward)
        return tq

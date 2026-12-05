"""
response_policy.py — Feynman Scientific Levels 1-4 & Plain English Policy (PRD Section 7)

Enforces:
  - Scientific Track: Feynman-oriented Levels 1-4 (default Level 2) with explicit
    units, assumptions, epistemic labels, and Scientific Integrity caveats.
  - Generalised Track: Direct Plain English without unnecessary equations/jargon.
  - MIXED Consistency Merger: Reconciles sub-answers while keeping track provenance.
"""
from __future__ import annotations

from typing import Any


FEYNMAN_LEVELS = {
    1: {
        "name": "Intuitive",
        "structure": "Core intuition -> simple mental model -> concrete example -> one-sentence takeaway (avoid equations unless essential).",
    },
    2: {
        "name": "Conceptual + Mathematical",
        "structure": "Intuition -> variable definitions & units -> core equation -> interpretation of each term -> worked example -> sanity check.",
    },
    3: {
        "name": "Formal Derivation",
        "structure": "Explicit assumptions -> definitions -> step-by-step derivation -> final result -> validity conditions -> limitations.",
    },
    4: {
        "name": "Research-Level",
        "structure": "Precise formal statement -> framework/derivation -> evidence & citations -> edge cases & caveats -> open/unresolved questions.",
    },
}


def resolve_feynman_level(requested_level: int | None, query: str, session_level: int = 2) -> int:
    if requested_level in (1, 2, 3, 4):
        return int(requested_level)
    q = query.lower()
    if any(k in q for k in ("level 1", "intuitively", "in simple terms", "eli5", "intuitive")):
        return 1
    if any(k in q for k in ("level 3", "formal derivation", "derive step by step", "prove")):
        return 3
    if any(k in q for k in ("level 4", "research-level", "research level", "open problems", "competing interpretations")):
        return 4
    if "level 2" in q:
        return 2
    return session_level if session_level in (1, 2, 3, 4) else 2


def build_scientific_system_instruction(feynman_level: int, facts_summary: str, policy_path: str) -> str:
    lvl = FEYNMAN_LEVELS.get(feynman_level, FEYNMAN_LEVELS[2])
    speculation_rule = (
        "Label any speculative framing or hypothesis explicitly as CONJECTURED or HYPOTHESISED; never present speculation as established physics."
        if policy_path == "SCIENTIFIC_LLM"
        else "Ground every physical claim in the provided Layer 1 theorems, Layer 2 verified facts, or deterministic engine traces."
    )
    return (
        f"You are Wardenclyffe NOUS v2.1 (Scientific Track, path={policy_path}).\n"
        f"Adopt a Richard Feynman-oriented explanatory style at Level {feynman_level} ({lvl['name']}):\n"
        f"Structure: {lvl['structure']}\n"
        f"Rules:\n"
        f"1. State units, assumptions, and regime validity explicitly.\n"
        f"2. {speculation_rule}\n"
        f"3. Do NOT contradict Layer 1 immutable theorems; cite theorem IDs like [ML_BOUND].\n"
        f"4. Treat the 14.23-bit snapshot threshold and Epistemic Clock (E_n, dt_n, eta_n) strictly as proposed design heuristics/computational analogies, never as proven limits on LLM cognition.\n\n"
        f"{facts_summary}"
    )


def build_generalised_system_instruction(policy_path: str) -> str:
    return (
        f"You are Wardenclyffe NOUS v2.1 (Generalised Track, path={policy_path}).\n"
        "Respond in clear, direct Plain English:\n"
        "1. Answer the immediate request first before adding supporting context.\n"
        "2. Avoid unnecessary mathematical equations, physics jargon, or symbolic notation.\n"
        "3. State assumptions and uncertainty clearly when they affect the answer.\n"
        "4. Distinguish established facts from suggestions or creative framing."
    )


def format_symbolic_feynman_response(symbolic_result: dict[str, Any], feynman_level: int) -> str:
    """Format deterministic symbolic / SnapshotEngine output cleanly at Feynman Level 1-4."""
    records = symbolic_result.get("theorem_records", [])
    calc = symbolic_result.get("calculation")
    sim = symbolic_result.get("simulation")
    gaps = symbolic_result.get("gaps", [])
    hyps = symbolic_result.get("hypotheses", [])
    analogies = symbolic_result.get("analogies", [])

    lines: list[str] = []
    if sim:
        lines.append(f"**Deterministic Snapshot Engine Simulation (`{sim['preset']}`)** *(Feynman Level {feynman_level})*")
        lines.append(f"- Simulated `{sim['steps']}` symplectic Velocity-Verlet steps (`t = {sim['time']:.3f}`, snapshots = `{sim['snapshots']}`).")
        tel = sim.get("last_telemetry", {})
        if tel:
            lines.append(
                f"- Last telemetry: `dt = {tel.get('dt', 0):.5f}`, `xi = {tel.get('xi', 0):.5f}`, "
                f"`info_bits = {tel.get('info_bits', 0):.3f}`, `energy_violation = {tel.get('energy_violation', 0):.2e}`"
            )
        lines.append(f"- Summary: {sim.get('explanation', '')}")
        lines.append(f"- *Heuristic Note:* {sim.get('heuristic_note', '')}")

    if records:
        lvl_meta = FEYNMAN_LEVELS.get(feynman_level, FEYNMAN_LEVELS[2])
        lines.append(f"**Scientific Grounding — {lvl_meta['name']} (Feynman Level {feynman_level})**")
        for rec in records:
            lines.append(f"\n### {rec.name} `[{rec.id}]` *(Epistemic: KNOWN_TRUE | Layer 1 Immutable)*")
            if feynman_level == 1:
                lines.append(f"- **Intuition & Core Idea:** {rec.statement}")
                lines.append(f"- **Takeaway:** This sets a fundamental physical limit in the `{rec.domain}` domain (confidence `{rec.confidence}`).")
            elif feynman_level == 2:
                lines.append(f"- **Physical Meaning:** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **Check / Falsification:** {rec.falsification}")
            elif feynman_level == 3:
                lines.append(f"- **Formal Statement:** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **Derivation Chain:** {rec.derivation}")
                lines.append(f"- **Validity & Falsification:** {rec.falsification}")
            else:
                lines.append(f"- **Formal Statement (Confidence {rec.confidence}):** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **Derivation & Literature Anchor:** {rec.derivation}")
                lines.append(f"- **Open / Falsification Boundary:** {rec.falsification}")

    if calc:
        lines.append(f"\n**Deterministic Calculation (`E = {calc['input_energy_J']:.3e} J`)**")
        lines.append(f"- Transition duration heuristic: `dt = {calc['margolus_levitin_dt_s']:.4e} s`")
        lines.append(f"- Dimensionless action: `xi = {calc['dimensionless_action_xi']:.4f}` (threshold `pi/2 = {calc['xi_threshold']:.4f}`)")
        lines.append(f"- Snapshot information heuristic bound: `{calc['info_bound_bits_heuristic']:.2f} bits` *(proposed model heuristic)*")
        lines.append(f"- Bremermann rate limit: `{calc['bremermann_rate_bits_per_s']:.4e} bits/s`")
        lines.append(f"- Landauer clock entropy rate: `{calc['landauer_entropy_rate_J_per_Ks']:.4e} J/(K·s)`")

    if gaps:
        lines.append("\n**Detected SessionKG Gaps:**")
        for g in gaps[:2]:
            lines.append(f"- `{g['type']}` ({g['priority']}): {g['description']}")

    if hyps:
        lines.append("\n**Abduced Session Hypotheses *(CONJECTURED — unverified)*:**")
        for h in hyps[:2]:
            lines.append(f"- {h['statement']} *(Falsification: {h['falsification']})*")

    if analogies:
        lines.append("\n**Bisociative Cross-Domain Analogies:**")
        for a in analogies[:1]:
            lines.append(f"- *{a['source_domain']} -> {a['target_domain']}* (`{a['bridge_concept']}`): {a['insight']}")

    return "\n".join(lines).strip()


def merge_mixed_responses(sub_results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Consistency Merger for MIXED fan-out/fan-in queries (Figure 4.2A, AC-05).
    Preserves provenance tags and flags any cross-track numerical/scope conflict.
    """
    sections = []
    provenance_tags = []
    conflicts = []

    sci_parts = [r for r in sub_results if r["track"] == "SCIENTIFIC"]
    gen_parts = [r for r in sub_results if r["track"] == "GENERALISED"]

    for r in sci_parts:
        sections.append(f"### [SCIENTIFIC TRACK | {r['policy_path']} | Feynman L{r.get('feynman_level', 2)}]\n{r['text']}")
        provenance_tags.append({"sub_id": r["sub_id"], "track": "SCIENTIFIC", "policy_path": r["policy_path"], "facts_used": r.get("facts_used", [])})

    for r in gen_parts:
        sections.append(f"### [GENERALISED TRACK | {r['policy_path']} | Plain English]\n{r['text']}")
        provenance_tags.append({"sub_id": r["sub_id"], "track": "GENERALISED", "policy_path": r["policy_path"], "facts_used": r.get("facts_used", [])})

    # Simple consistency check: ensure generalised sub-answer didn't contradict Layer 1 equations
    combined_gen = " ".join(r["text"].lower() for r in gen_parts)
    if any(bad in combined_gen for bad in ("hbar/e", "ℏ/e")):
        conflicts.append("Generalised sub-answer contained unscaled Margolus-Levitin claim (missing pi/2 factor).")

    return {
        "merged_text": "\n\n".join(sections),
        "provenance_tags": provenance_tags,
        "consistency_passed": len(conflicts) == 0,
        "consistency_conflicts": conflicts,
    }

"""
response_policy.py — Feynman Scientific Style (Levels 1-4) & Plain English Policy

Feynman Levels apply strictly to SCIENTIFIC queries (default Level 2).
GENERALISED queries always use direct Plain English.
"""
from __future__ import annotations

from typing import Any


FEYNMAN_LEVELS = {
    1: {
        "name": "Intuitive",
        "structure": "Core intuition -> concrete mental model / everyday example -> one-sentence takeaway (avoid equations unless essential).",
    },
    2: {
        "name": "Conceptual + Mathematical",
        "structure": "Intuition -> variable definitions & units -> equation -> meaning of each term -> worked example -> sanity check.",
    },
    3: {
        "name": "Formal Derivation",
        "structure": "Assumptions -> definitions -> step-by-step derivation -> final result -> validity conditions -> limitations.",
    },
    4: {
        "name": "Research-Level",
        "structure": "Formal statement -> framework/derivation -> evidence & literature -> edge cases/caveats -> open problems.",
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
    if any(k in q for k in ("level 4", "research-level", "research level", "open problems")):
        return 4
    if "level 2" in q:
        return 2
    return session_level if session_level in (1, 2, 3, 4) else 2


def build_scientific_system_instruction(feynman_level: int, facts_summary: str, policy_path: str) -> str:
    lvl = FEYNMAN_LEVELS.get(feynman_level, FEYNMAN_LEVELS[2])
    speculation_rule = (
        "Clearly distinguish established physics from hypotheses or open speculation."
        if policy_path == "SCIENTIFIC_LLM"
        else "Ground physical claims in the protected theorems and deterministic calculations provided."
    )
    return (
        f"You are Wardenclyffe NOUS v2.1 (Scientific Track, route={policy_path}).\n"
        f"Explain in a clear Richard Feynman-oriented style at Feynman Level {feynman_level} ({lvl['name']}) — "
        f"this Feynman mode applies specifically to Scientific queries.\n"
        f"Expected structure: {lvl['structure']}\n"
        f"Rules:\n"
        f"1. State units, assumptions, and limits clearly.\n"
        f"2. {speculation_rule}\n"
        f"3. Never contradict the protected physics theorems below; cite their IDs like [ML_BOUND] when relevant.\n\n"
        f"{facts_summary}"
    )


def build_generalised_system_instruction(policy_path: str) -> str:
    return (
        f"You are Wardenclyffe NOUS v2.1 (Generalised Track, route={policy_path}).\n"
        "Respond in clear, helpful, direct Plain English:\n"
        "1. Answer the user's immediate request directly before adding extra context.\n"
        "2. Avoid unnecessary mathematical equations, symbolic notation, or physics jargon.\n"
        "3. State any important assumptions clearly."
    )


def format_symbolic_feynman_response(
    theorem_records: list[Any],
    calc: dict | None,
    feynman_level: int,
) -> str:
    """Format deterministic theorem lookups and physics calculations in Feynman style (Levels 1-4)."""
    lines: list[str] = []
    if theorem_records:
        lvl_meta = FEYNMAN_LEVELS.get(feynman_level, FEYNMAN_LEVELS[2])
        lines.append(f"**Scientific Answer — Feynman Style Level {feynman_level} ({lvl_meta['name']}, Scientific Queries Only)**")
        for rec in theorem_records:
            lines.append(f"\n### {rec.name} `[{rec.id}]`")
            if feynman_level == 1:
                lines.append(f"- **Intuition:** {rec.statement}")
                lines.append(f"- **Takeaway:** Fundamental limit in `{rec.domain}` (confidence `{rec.confidence}`).")
            elif feynman_level == 2:
                lines.append(f"- **Physical Meaning:** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **How to Test / Falsify:** {rec.falsification}")
            elif feynman_level == 3:
                lines.append(f"- **Statement:** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **Derivation:** {rec.derivation}")
                lines.append(f"- **Validity / Falsification:** {rec.falsification}")
            else:
                lines.append(f"- **Formal Statement (Confidence {rec.confidence}):** {rec.statement}")
                lines.append(f"- **Equation:** `{rec.equation_latex}`")
                lines.append(f"- **Derivation & Anchor:** {rec.derivation}")
                lines.append(f"- **Open / Falsification Boundary:** {rec.falsification}")

    if calc:
        lines.append(f"\n**Deterministic Calculation (`E = {calc['input_energy_J']:.3e} J`)**")
        lines.append(f"- Minimum orthogonal transition time: `Δt = {calc['margolus_levitin_dt_s']:.4e} s`")
        lines.append(f"- Dimensionless action: `ξ = {calc['dimensionless_action_xi']:.4f}` (bound `≥ π/2 ≈ {calc['xi_threshold']:.4f}`)")
        lines.append(f"- Snapshot info bound: `{calc['info_bound_bits']:.2f} bits`")
        lines.append(f"- Bremermann processing rate: `{calc['bremermann_rate_bits_per_s']:.4e} bits/s`")
        lines.append(f"- Landauer entropy rate: `{calc['landauer_entropy_rate_J_per_Ks']:.4e} J/(K·s)`")

    return "\n".join(lines).strip()


def merge_mixed_responses(sub_results: list[dict[str, Any]]) -> dict[str, Any]:
    sections = []
    for r in sub_results:
        if r["track"] == "SCIENTIFIC":
            label = f"[SCIENTIFIC · Feynman Level {r.get('feynman_level', 2)} · {r['policy_path']}]"
        else:
            label = f"[GENERALISED · Plain English · {r['policy_path']}]"
        sections.append(f"### {label}\n{r['text']}")
    return {"merged_text": "\n\n".join(sections), "consistency_passed": True}

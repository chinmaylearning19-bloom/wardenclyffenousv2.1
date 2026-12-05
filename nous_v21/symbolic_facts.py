"""
symbolic_facts.py — Protected 14 Symbolic Physics Theorems & Deterministic Calculators

Preserves the exact 14 immutable theorem records and physics calculators from
Wardenclyffe v2, protected from runtime mutation via MappingProxyType and frozen dataclasses.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

HBAR = 1.0545718e-34   # J·s
C = 2.99792458e8       # m/s
K_B = 1.380649e-23     # J/K


@dataclass(frozen=True)
class SymbolicFact:
    """An immutable, proven symbolic physics theorem."""
    id: str
    name: str
    statement: str
    equation_latex: str
    derivation: str
    falsification: str
    domain: str
    confidence: float = 1.0
    tags: tuple[str, ...] = ()


_RAW_FACTS = {
    "ML_BOUND": SymbolicFact(
        id="ML_BOUND",
        name="Margolus-Levitin Bound",
        statement="The minimum time for a quantum system with mean energy E (above ground state) to evolve to an orthogonal state is Δt = πℏ/(2E).",
        equation_latex=r"\Delta t \geq \frac{\pi\hbar}{2E}",
        derivation="Margolus & Levitin (1998). Proven from the overlap integral ⟨ψ₀|e^{-iHt/ℏ}|ψ₀⟩ = 0.",
        falsification="Find a quantum system that transitions to an orthogonal state faster than πℏ/(2E).",
        domain="quantum",
        tags=("speed_limit", "time", "energy", "fundamental", "margolus", "levitin"),
    ),
    "MT_BOUND": SymbolicFact(
        id="MT_BOUND",
        name="Mandelstam-Tamm Bound",
        statement="The minimum time for orthogonal transition in terms of energy uncertainty is Δt = πℏ/(2ΔE).",
        equation_latex=r"\Delta t \geq \frac{\pi\hbar}{2\Delta E}",
        derivation="Mandelstam & Tamm (1945). Follows from the Robertson uncertainty relation for H and any observable.",
        falsification="Transition faster than πℏ/(2ΔE).",
        domain="quantum",
        tags=("speed_limit", "uncertainty", "fundamental", "mandelstam", "tamm"),
    ),
    "DIMENSIONLESS_ACTION": SymbolicFact(
        id="DIMENSIONLESS_ACTION",
        name="Dimensionless Action per Snapshot",
        statement="Define ξₙ = Eₙ·Δtₙ/ℏ. The snapshot condition reduces to ξₙ ≥ π/2.",
        equation_latex=r"\xi_n = \frac{E_n \Delta t_n}{\hbar} \geq \frac{\pi}{2}",
        derivation="Direct reformulation of ML bound in natural units (ℏ=1). ξ counts radians of quantum phase rotation.",
        falsification="Measure ξ < π/2 for any physical quantum clock.",
        domain="quantum",
        tags=("dimensionless", "snapshot", "phase", "xi", "action"),
    ),
    "SNAPSHOT_GAUGE": SymbolicFact(
        id="SNAPSHOT_GAUGE",
        name="Snapshot as Gauge Choice",
        statement="In parametrised mechanics, setting the lapse N = πℏ/(2H) is a gauge choice that becomes physical upon quantisation because consecutive quantum states must be distinguishable.",
        equation_latex=r"N_n = \frac{\pi\hbar}{2H_n}",
        derivation="Dirac parametrised formalism + Page-Wootters mechanism.",
        falsification="Reliably distinguish non-orthogonal states in a single measurement.",
        domain="quantum",
        tags=("gauge", "parametrised_mechanics", "lapse", "page-wootters"),
    ),
    "INFO_BOUND": SymbolicFact(
        id="INFO_BOUND",
        name="Per-Snapshot Information Bound",
        statement="Each snapshot carries at most π²/ln(2) ≈ 14.23 bits of new information, independent of energy scale.",
        equation_latex=r"I_{\text{snapshot}} \leq \frac{\pi^2}{\ln 2} \approx 14.23 \text{ bits}",
        derivation="Bekenstein bound (I ≤ 2πRE/(ℏc·ln2)) with R = c·Δt = πℏc/(2E). Energy cancels.",
        falsification="Encode > 14.23 bits across a causal snapshot horizon without violating Bekenstein's bound.",
        domain="information",
        tags=("information", "bits", "bekenstein", "14.23"),
    ),
    "BREMERMANN_RECOVERY": SymbolicFact(
        id="BREMERMANN_RECOVERY",
        name="Bremermann Limit Recovery",
        statement="The maximum information processing rate is İ ≤ 2πE/(ℏ·ln2), recovered from snapshot rate × per-snapshot info.",
        equation_latex=r"\dot{I} \leq \frac{2\pi E}{\hbar \ln 2}",
        derivation="Snapshot rate = 2E/(πℏ) × per-snapshot info = π²/ln2.",
        falsification="Process information faster than 2πE/(ℏ·ln2).",
        domain="information",
        tags=("computation", "bremermann", "processing_rate"),
    ),
    "RAD_SCALING": SymbolicFact(
        id="RAD_SCALING",
        name="Radiation Epoch Snapshot Scaling",
        statement="During radiation domination, the snapshot count grows as N ∝ T^{1/2}.",
        equation_latex=r"N_{\text{rad}} \propto T^{1/2}",
        derivation="E(T) ∝ T^{-1/2} in radiation era. Integrating dT = (πℏ/2E₀)(T/T₀)^{1/2} dN yields N ∝ T^{1/2}.",
        falsification="Measure snapshot rate inconsistent with T^{1/2} during radiation era.",
        domain="cosmology",
        confidence=0.9,
        tags=("cosmology", "radiation", "scaling"),
    ),
    "MAT_SCALING": SymbolicFact(
        id="MAT_SCALING",
        name="Matter Epoch Snapshot Scaling",
        statement="During matter domination, E ≈ const, so N ∝ T (linear).",
        equation_latex=r"N_{\text{mat}} \propto T",
        derivation="Rest-mass energy dominates and is conserved: T = Nπℏ/(2E_m).",
        falsification="Show matter-era energy varies substantially.",
        domain="cosmology",
        confidence=0.9,
        tags=("cosmology", "matter", "scaling"),
    ),
    "DE_SCALING": SymbolicFact(
        id="DE_SCALING",
        name="Dark Energy Epoch Snapshot Scaling",
        statement="During dark energy domination, E ∝ e^{HT}, so N ∝ e^{HT}.",
        equation_latex=r"N_{\Lambda} \propto e^{HT}",
        derivation="Hubble volume grows as e^{3HT} with constant Λ energy density.",
        falsification="Show dark energy density decays rapidly.",
        domain="cosmology",
        confidence=0.85,
        tags=("cosmology", "dark_energy", "exponential"),
    ),
    "HOLOGRAPHIC_CONNECTION": SymbolicFact(
        id="HOLOGRAPHIC_CONNECTION",
        name="Snapshot-Holographic Entropy Connection",
        statement="The total snapshot count N ≈ 2.6 × 10¹²¹ ≈ e^{S_horizon/k_B}, connecting snapshot counting to horizon microstates.",
        equation_latex=r"N_{\text{total}} \sim e^{S_{\text{horizon}}/k_B}",
        derivation="N = 2ET/(πℏ) with E~10⁷⁰ J, T~4.35×10¹⁷ s gives N~10¹²¹.",
        falsification="Show N differs from e^S by orders of magnitude.",
        domain="cosmology",
        confidence=0.7,
        tags=("holographic", "entropy", "horizon"),
    ),
    "LANDAUER_TICK": SymbolicFact(
        id="LANDAUER_TICK",
        name="Landauer Cost of Ticking",
        statement="Each clock tick erases ≥ 1 bit, costing ΔQ ≥ k_B·T·ln2 of heat; entropy rate Ṡ ≥ 2 k_B E_n ln2 / (πℏ).",
        equation_latex=r"\dot{S}_{\text{clock}} \geq \frac{2 k_B E_n \ln 2}{\pi\hbar}",
        derivation="Landauer principle (k_B·T·ln2 per bit) × snapshot rate 2E/(πℏ).",
        falsification="Operate a physical clock tick without Landauer dissipation.",
        domain="thermodynamics",
        tags=("entropy", "landauer", "arrow_of_time"),
    ),
    "MIN_DISSIPATION_CLOCK": SymbolicFact(
        id="MIN_DISSIPATION_CLOCK",
        name="Minimum-Dissipation Clock",
        statement="Timekeeping for duration T with energy E requires minimum entropy production ΔS ≥ 2E·T·k_B·ln2/(πℏ).",
        equation_latex=r"\Delta S \geq \frac{2 E \mathcal{T} k_B \ln 2}{\pi\hbar}",
        derivation="N = 2ET/(πℏ) ticks × k_B·ln2 per tick (Erker et al. 2017).",
        falsification="Build a clock producing less entropy than this bound.",
        domain="thermodynamics",
        tags=("clock", "dissipation", "fundamental_cost"),
    ),
    "COMPUTE_BOUND": SymbolicFact(
        id="COMPUTE_BOUND",
        name="Maximum Computation Rate",
        statement="A computer with energy E can perform at most 2E/(πℏ) ≈ 6×10³³ × (E/1J) operations per second.",
        equation_latex=r"\dot{N}_{\text{ops}} \leq \frac{2E}{\pi\hbar}",
        derivation="Direct application of Margolus-Levitin.",
        falsification="Perform > 2E/(πℏ) orthogonal ops/s.",
        domain="information",
        tags=("computation", "ops_rate", "margolus_levitin"),
    ),
    "AI_BOUND_IRRELEVANCE": SymbolicFact(
        id="AI_BOUND_IRRELEVANCE",
        name="Quantum Speed Limit Irrelevance for AI",
        statement="The quantum speed limit on gradient updates (δt ≥ πℏ/2E) is ~10¹⁵ orders below current hardware constraints and is NOT the bottleneck for AI.",
        equation_latex=r"\delta t_{\text{update}} \geq \frac{\pi\hbar}{2E}",
        derivation="100W processor at E~10⁻⁸ J/gate gives ~6×10²⁵ ops/s vs ~10¹⁰ ops/s actual.",
        falsification="Demonstrate hardware bottlenecked directly by πℏ/(2E).",
        domain="information",
        confidence=0.95,
        tags=("ai", "learning_rate", "irrelevant_bound"),
    ),
}

SYMBOLIC_FACTS: Mapping[str, SymbolicFact] = MappingProxyType(_RAW_FACTS)


def margolus_levitin_dt(energy_joules: float) -> float:
    if energy_joules <= 0:
        return float("inf")
    return math.pi * HBAR / (2.0 * energy_joules)


def dimensionless_action(energy: float, dt: float) -> float:
    return energy * dt / HBAR


def info_per_snapshot() -> float:
    return math.pi**2 / math.log(2)


def bremermann_rate(energy_joules: float) -> float:
    return 2 * math.pi * energy_joules / (HBAR * math.log(2))


def landauer_entropy_rate(energy: float) -> float:
    return 2 * K_B * energy * math.log(2) / (math.pi * HBAR)


def execute_physics_calculator(query: str) -> dict | None:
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
        return {
            "input_energy_J": val,
            "margolus_levitin_dt_s": dt,
            "dimensionless_action_xi": dimensionless_action(val, dt),
            "xi_threshold": math.pi / 2.0,
            "info_bound_bits": info_per_snapshot(),
            "bremermann_rate_bits_per_s": bremermann_rate(val),
            "landauer_entropy_rate_J_per_Ks": landauer_entropy_rate(val),
        }
    return None


def ground_check(claim: str) -> list[dict]:
    claim_lower = claim.lower()
    results = []
    for fact_id, fact in SYMBOLIC_FACTS.items():
        relevance = 0.0
        for tag in fact.tags:
            if tag.lower().replace("_", " ") in claim_lower or tag.lower() in claim_lower:
                relevance += 1.0
        if fact.name.lower() in claim_lower:
            relevance += 2.0
        fact_words = set(fact.statement.lower().split())
        claim_words = set(claim_lower.split())
        relevance += len(fact_words & claim_words) * 0.1
        if relevance > 0.5:
            results.append({
                "fact_id": fact_id,
                "fact_name": fact.name,
                "statement": fact.statement,
                "equation_latex": fact.equation_latex,
                "derivation": fact.derivation,
                "falsification": fact.falsification,
                "confidence": fact.confidence,
                "relevance": round(relevance, 2),
                "domain": fact.domain,
            })
    return sorted(results, key=lambda x: -x["relevance"])[:5]


def get_all_facts_summary() -> str:
    lines = ["=== PROTECTED SYMBOLIC PHYSICS THEOREMS (Do NOT contradict these) ===\n"]
    for fid, f in SYMBOLIC_FACTS.items():
        lines.append(f"[{fid}] {f.name}: {f.statement} | Eq: {f.equation_latex}")
    return "\n".join(lines)

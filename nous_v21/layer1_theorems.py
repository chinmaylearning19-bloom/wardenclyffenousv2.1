"""
layer1_theorems.py — Layer 1 Immutable Symbolic Physics Core (14 Protected Theorems)

Preserves the exact 14 theorem records and deterministic calculators from
Wardenclyffe v2 (`wardenclyffe_chat/symbolic_engine.py`) while enforcing a hard
runtime write-lock (AC-11, AC-19) and SHA-256 integrity verification.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

# ═══════════════════════════════════════════════════════════════
#  FUNDAMENTAL CONSTANTS (SI)
# ═══════════════════════════════════════════════════════════════
HBAR = 1.0545718e-34   # J·s
C = 2.99792458e8       # m/s
K_B = 1.380649e-23     # J/K
G_NEWTON = 6.67430e-11 # m³/(kg·s²)
E_PLANCK = 1.956e9     # J
T_PLANCK = 5.391e-44   # s
L_PLANCK = 1.616e-35   # m


class Layer1ImmutabilityError(PermissionError):
    """Raised when any runtime component attempts to mutate Layer 1 theorems."""


@dataclass(frozen=True)
class SymbolicFact:
    """An immutable, proven symbolic fact with derivation and falsification."""
    id: str
    name: str
    statement: str
    equation_latex: str
    derivation: str
    falsification: str
    domain: str
    confidence: float = 1.0
    tags: tuple[str, ...] = ()
    lifecycle_status: str = "IMMUTABLE_CORE"


_RAW_FACTS = {
    "ML_BOUND": SymbolicFact(
        id="ML_BOUND",
        name="Margolus-Levitin Bound",
        statement="The minimum time for a quantum system with mean energy E (above ground state) to evolve to an orthogonal state is Δt = πℏ/(2E).",
        equation_latex=r"\\Delta t \\geq \\frac{\\pi\\hbar}{2E}",
        derivation="Margolus & Levitin (1998). Proven from the overlap integral ⟨ψ₀|e^{-iHt/ℏ}|ψ₀⟩ = 0.",
        falsification="Find a quantum system that transitions to an orthogonal state faster than πℏ/(2E). No such system has been found.",
        domain="quantum",
        tags=("speed_limit", "time", "energy", "fundamental"),
    ),
    "MT_BOUND": SymbolicFact(
        id="MT_BOUND",
        name="Mandelstam-Tamm Bound",
        statement="The minimum time for orthogonal transition in terms of energy uncertainty is Δt = πℏ/(2ΔE).",
        equation_latex=r"\\Delta t \\geq \\frac{\\pi\\hbar}{2\\Delta E}",
        derivation="Mandelstam & Tamm (1945). Follows from the Robertson uncertainty relation for H and any observable.",
        falsification="Same as ML_BOUND but parameterized by ΔE instead of E.",
        domain="quantum",
        tags=("speed_limit", "uncertainty", "fundamental"),
    ),
    "DIMENSIONLESS_ACTION": SymbolicFact(
        id="DIMENSIONLESS_ACTION",
        name="Dimensionless Action per Snapshot",
        statement="Define ξₙ = Eₙ·Δtₙ. The entire snapshot theory reduces to the single inequality ξₙ ≥ π/2.",
        equation_latex=r"\\xi_n = E_n \\Delta t_n \\geq \\frac{\\pi}{2}",
        derivation="Direct reformulation of ML bound in natural units (ℏ=1). ξ counts radians of quantum phase rotation.",
        falsification="Measure ξ < π/2 for any physical clock. This would violate the Margolus-Levitin theorem.",
        domain="quantum",
        tags=("dimensionless", "snapshot", "phase"),
    ),
    "SNAPSHOT_GAUGE": SymbolicFact(
        id="SNAPSHOT_GAUGE",
        name="Snapshot as Gauge Choice",
        statement="In parametrised mechanics, setting the lapse N = πℏ/(2H) is a gauge choice that becomes physical upon quantisation, because consecutive quantum states must be distinguishable.",
        equation_latex=r"N_n = \\frac{\\pi\\hbar}{2H_n}",
        derivation="Dirac parametrised formalism + Page-Wootters mechanism. The lapse is gauge-free classically but fixed quantum-mechanically.",
        falsification="Show that non-orthogonal states can be reliably distinguished in a single measurement. This contradicts quantum measurement theory.",
        domain="quantum",
        tags=("gauge", "parametrised_mechanics", "lapse"),
    ),
    "INFO_BOUND": SymbolicFact(
        id="INFO_BOUND",
        name="Per-Snapshot Information Bound",
        statement="Each snapshot carries at most π²/ln(2) ≈ 14.23 bits of new information, independent of energy scale.",
        equation_latex=r"I_{\\text{snapshot}} \\leq \\frac{\\pi^2}{\\ln 2} \\approx 14.23 \\text{ bits}",
        derivation="Bekenstein bound (I ≤ 2πRE/(ℏc·ln2)) with R = c·Δt = πℏc/(2E). Energy cancels exactly.",
        falsification="Encode > 14.23 bits in a single snapshot. The Bekenstein bound would need to be violated.",
        domain="information",
        tags=("information", "bits", "bekenstein", "universal_constant"),
    ),
    "BREMERMANN_RECOVERY": SymbolicFact(
        id="BREMERMANN_RECOVERY",
        name="Bremermann Limit Recovery",
        statement="The maximum information processing rate is İ ≤ 2πE/(ℏ·ln2), recovered from snapshot rate × per-snapshot info.",
        equation_latex=r"\\dot{I} \\leq \\frac{2\\pi E}{\\hbar \\ln 2}",
        derivation="Snapshot rate = 2E/(πℏ) × per-snapshot info = π²/ln2. Product = 2πE/(ℏ·ln2).",
        falsification="Process information faster than the Bremermann limit. Never observed.",
        domain="information",
        tags=("computation", "bremermann", "processing_rate"),
    ),
    "RAD_SCALING": SymbolicFact(
        id="RAD_SCALING",
        name="Radiation Epoch Snapshot Scaling",
        statement="During radiation domination, the snapshot count grows as N ∝ T^{1/2}. The universe ticks more slowly as it cools.",
        equation_latex=r"N_{\\text{rad}} \\propto T^{1/2}",
        derivation="E(T) ∝ T^{-1/2} in radiation era. Solving dT = (πℏ/2E₀)(T/T₀)^{1/2} dN gives N ∝ T^{1/2}.",
        falsification="Measure snapshot rate inconsistent with T^{1/2} during radiation era. Requires Planck-epoch observations.",
        domain="cosmology",
        confidence=0.9,
        tags=("cosmology", "radiation", "scaling"),
    ),
    "MAT_SCALING": SymbolicFact(
        id="MAT_SCALING",
        name="Matter Epoch Snapshot Scaling",
        statement="During matter domination, E ≈ const, so N ∝ T (linear). The universe ticks at a steady rate.",
        equation_latex=r"N_{\\text{mat}} \\propto T",
        derivation="Rest-mass energy dominates and is conserved: E ≈ E_m. Then T = Nπℏ/(2E_m).",
        falsification="Show matter-era energy is not approximately constant. Would require exotic matter interactions.",
        domain="cosmology",
        confidence=0.9,
        tags=("cosmology", "matter", "scaling"),
    ),
    "DE_SCALING": SymbolicFact(
        id="DE_SCALING",
        name="Dark Energy Epoch Snapshot Scaling",
        statement="During dark energy domination, E ∝ e^{HT}, so N ∝ e^{HT}. The universe ticks exponentially faster.",
        equation_latex=r"N_{\\Lambda} \\propto e^{HT}",
        derivation="Λ energy density is constant but Hubble volume grows as e^{3HT}, so E ∝ e^{HT}. Most snapshots lie in the future.",
        falsification="Show dark energy density decreases. Some quintessence models predict this.",
        domain="cosmology",
        confidence=0.85,
        tags=("cosmology", "dark_energy", "exponential"),
    ),
    "HOLOGRAPHIC_CONNECTION": SymbolicFact(
        id="HOLOGRAPHIC_CONNECTION",
        name="Snapshot-Holographic Entropy Connection",
        statement="The total snapshot count N ≈ 2.6 × 10¹²¹ ≈ e^{S_horizon}, connecting snapshot counting to cosmological horizon microstates.",
        equation_latex=r"N_{\\text{total}} \\sim e^{S_{\\text{horizon}}/k_B}",
        derivation="N = 2E·T/(πℏ) with E~10⁷⁰ J, T~4.35×10¹⁷ s gives N~10¹²¹. S_horizon = A/(4ℓ²_P) ~ 10¹²².",
        falsification="Show that N ≠ e^S to better than order-of-magnitude. Requires precise cosmological energy accounting.",
        domain="cosmology",
        confidence=0.7,
        tags=("holographic", "entropy", "deep_connection"),
    ),
    "LANDAUER_TICK": SymbolicFact(
        id="LANDAUER_TICK",
        name="Landauer Cost of Ticking",
        statement="Each snapshot (clock tick) erases ≥ 1 bit, costing ΔQ ≥ k_B·T·ln2 of heat. Higher-energy clocks produce more entropy per unit time.",
        equation_latex=r"\\dot{S}_{\\text{clock}} \\geq \\frac{2 k_B E_n \\ln 2}{\\pi\\hbar}",
        derivation="Landauer principle (1 bit erasure costs k_B·T·ln2) × snapshot rate 2E/(πℏ).",
        falsification="Operate a clock that ticks without dissipation. Violates the Landauer principle.",
        domain="thermodynamics",
        tags=("entropy", "landauer", "arrow_of_time"),
    ),
    "MIN_DISSIPATION_CLOCK": SymbolicFact(
        id="MIN_DISSIPATION_CLOCK",
        name="Minimum-Dissipation Clock",
        statement="Timekeeping for duration T with energy E requires minimum entropy production ΔS ≥ 2E·T·k_B·ln2/(πℏ).",
        equation_latex=r"\\Delta S \\geq \\frac{2 E \\mathcal{T} k_B \\ln 2}{\\pi\\hbar}",
        derivation="N = 2ET/(πℏ) snapshots, each erasing 1 bit. Total = N·k_B·ln2. Independently derived by Erker et al. (2017).",
        falsification="Build a clock producing less entropy than this bound. Would violate Landauer.",
        domain="thermodynamics",
        tags=("clock", "dissipation", "fundamental_cost"),
    ),
    "COMPUTE_BOUND": SymbolicFact(
        id="COMPUTE_BOUND",
        name="Maximum Computation Rate",
        statement="A computer with total energy E can perform at most 2E/(πℏ) ≈ 6×10³³ × (E/1J) operations per second.",
        equation_latex=r"\\dot{N}_{\\text{ops}} \\leq \\frac{2E}{\\pi\\hbar}",
        derivation="Direct application of Margolus-Levitin. Each op is an orthogonal transition.",
        falsification="Perform more ops/s than 2E/(πℏ). Current tech is 10¹⁵ times below this limit.",
        domain="information",
        tags=("computation", "ops_rate", "margolus_levitin"),
    ),
    "AI_BOUND_IRRELEVANCE": SymbolicFact(
        id="AI_BOUND_IRRELEVANCE",
        name="Quantum Speed Limit Irrelevance for AI",
        statement="The quantum speed limit on gradient updates (δt ≥ πℏ/2E) is real but ~10¹⁵ orders below technological constraints. It is NOT the bottleneck for any foreseeable AI.",
        equation_latex=r"\\delta t_{\\text{update}} \\geq \\frac{\\pi\\hbar}{2E}",
        derivation="A 100W processor has E~10⁻⁸ J/gate, giving ML rate ~6×10²⁵ ops/s vs actual ~10¹⁰ ops/s.",
        falsification="Build hardware where the quantum speed limit becomes the bottleneck. Requires ~10¹⁵× improvement.",
        domain="information",
        confidence=0.95,
        tags=("AI", "learning_rate", "irrelevant_bound"),
    ),
}

SYMBOLIC_FACTS: Mapping[str, SymbolicFact] = MappingProxyType(_RAW_FACTS)
EXPECTED_THEOREM_COUNT = 14


def _compute_registry_checksum() -> str:
    payload = [
        {
            "id": f.id,
            "name": f.name,
            "statement": f.statement,
            "equation_latex": f.equation_latex,
            "domain": f.domain,
            "confidence": f.confidence,
        }
        for _, f in sorted(SYMBOLIC_FACTS.items())
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


LAYER1_CHECKSUM = _compute_registry_checksum()


class Layer1ImmutableStore:
    """Read-only runtime facade over the 14 protected theorems."""

    @property
    def theorems(self) -> Mapping[str, SymbolicFact]:
        return SYMBOLIC_FACTS

    def count(self) -> int:
        return len(SYMBOLIC_FACTS)

    def get(self, fact_id: str) -> SymbolicFact | None:
        return SYMBOLIC_FACTS.get(fact_id)

    def verify_integrity(self) -> dict:
        current_checksum = _compute_registry_checksum()
        return {
            "count": len(SYMBOLIC_FACTS),
            "expected_count": EXPECTED_THEOREM_COUNT,
            "checksum": current_checksum,
            "intact": len(SYMBOLIC_FACTS) == EXPECTED_THEOREM_COUNT and current_checksum == LAYER1_CHECKSUM,
        }

    # Explicit write-lock guards (AC-11, AC-19)
    def add_theorem(self, *args, **kwargs):
        raise Layer1ImmutabilityError(
            "Layer 1 IMMUTABLE_CORE is strictly read-only at runtime. "
            "Automated additions to the 14 protected theorem records are prohibited."
        )

    def update_theorem(self, *args, **kwargs):
        raise Layer1ImmutabilityError(
            "Layer 1 IMMUTABLE_CORE is strictly read-only at runtime. "
            "Automated modifications to the 14 protected theorem records are prohibited."
        )

    def delete_theorem(self, *args, **kwargs):
        raise Layer1ImmutabilityError(
            "Layer 1 IMMUTABLE_CORE is strictly read-only at runtime. "
            "Automated deletions from the 14 protected theorem records are prohibited."
        )

    def promote_to_layer1(self, *args, **kwargs):
        raise Layer1ImmutabilityError(
            "New physical theorems or verified facts may NEVER auto-enter Layer 1 IMMUTABLE_CORE."
        )


LAYER1_STORE = Layer1ImmutableStore()


# ═══════════════════════════════════════════════════════════════
#  PRESERVED SYMBOLIC COMPUTATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def margolus_levitin_dt(energy_joules: float) -> float:
    """Minimum transition time heuristic Δt = πℏ/(2E)."""
    if energy_joules <= 0:
        return float("inf")
    return math.pi * HBAR / (2.0 * energy_joules)


def dimensionless_action(energy: float, dt: float) -> float:
    """ξ = E·Δt/ℏ. Must be ≥ π/2 for a valid snapshot."""
    return energy * dt / HBAR


def info_per_snapshot() -> float:
    """π²/ln(2) ≈ 14.23 bits (proposed snapshot heuristic)."""
    return math.pi**2 / math.log(2)


def bremermann_rate(energy_joules: float) -> float:
    """Maximum info processing rate: 2πE/(ℏ·ln2) bits/s."""
    return 2 * math.pi * energy_joules / (HBAR * math.log(2))


def snapshot_count_constant_E(energy: float, total_time: float) -> float:
    """N = 2ET/(πℏ) for constant-energy epoch."""
    return 2 * energy * total_time / (math.pi * HBAR)


def landauer_entropy_rate(energy: float) -> float:
    """Minimum entropy production rate of a clock: 2E·k_B·ln2/(πℏ) in J/(K·s)."""
    return 2 * K_B * energy * math.log(2) / (math.pi * HBAR)


def cosmological_snapshot_count() -> float:
    """Estimated total snapshots in the observable universe."""
    E_tot = 1e70
    T_0 = 4.35e17
    return 2 * E_tot * T_0 / (math.pi * HBAR)


def ground_check(claim: str) -> list[dict]:
    """Check a natural language claim against the 14 Layer 1 symbolic facts."""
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
        overlap = len(fact_words & claim_words)
        relevance += overlap * 0.1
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
                "lifecycle_status": fact.lifecycle_status,
            })
    return sorted(results, key=lambda x: -x["relevance"])[:5]


def get_facts_for_domain(domain: str) -> list[SymbolicFact]:
    return [f for f in SYMBOLIC_FACTS.values() if f.domain == domain]


def get_all_facts_summary() -> str:
    lines = ["=== LAYER 1 IMMUTABLE SYMBOLIC FACTS (You MUST NOT contradict these) ===\n"]
    for fid, f in SYMBOLIC_FACTS.items():
        lines.append(f"[{fid}] {f.name}: {f.statement}")
        lines.append(f"   Equation: {f.equation_latex}")
        lines.append(f"   Confidence: {f.confidence}")
        lines.append("")
    return "\n".join(lines)

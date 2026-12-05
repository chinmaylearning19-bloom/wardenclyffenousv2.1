"""
feedback_manager.py — Quality Ledger, Composite Score Q & Isolated Bandit Rewards

Implements PRD Section 8 (AC-14, AC-15, AC-16):
  - Stores optional 1-5 user ratings O (Originality), A (Articulation), U (Perceived accuracy).
  - NEVER fabricates missing user ratings; missing ratings stay None (NULL).
  - Computes Q = 0.30*G + 0.15*O_norm + 0.15*A_norm + 0.15*U_norm + 0.25*V
    where rating_norm = (rating - 1) / 4.
  - Marks Q as `is_provisional=True` when any O/A/U inputs are missing.
  - Emits domain-isolated bandit reward updates where G & V gate satisfaction.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

from nous_v21.dual_track_router import DualTrackRouter


REWARD_FUNCTION_VERSION = "v2.1-reward-1.0"


def normalize_rating(rating: int | None) -> float | None:
    if rating is None:
        return None
    val = int(rating)
    if val < 1 or val > 5:
        raise ValueError(f"User rating must be in [1..5], got {rating!r}")
    return (val - 1) / 4.0


@dataclass
class QualityRecord:
    response_id: str
    request_id: str
    session_id: str
    domain: str
    track: str
    arm: int
    policy_path: str
    model_id: str
    G: float
    V: float
    O: int | None = None
    A: int | None = None
    U: int | None = None
    Q_provisional: float = 0.0
    Q_final: float | None = None
    is_provisional: bool = True
    bandit_reward_emitted: float = 0.0
    feedback_timestamp: str | None = None
    reward_version: str = REWARD_FUNCTION_VERSION

    def to_dict(self) -> dict:
        return {
            "response_id": self.response_id,
            "request_id": self.request_id,
            "session_id": self.session_id,
            "domain": self.domain,
            "track": self.track,
            "arm": self.arm,
            "policy_path": self.policy_path,
            "model_id": self.model_id,
            "G": round(self.G, 4),
            "V": round(self.V, 4),
            "O": self.O,
            "A": self.A,
            "U": self.U,
            "Q_provisional": round(self.Q_provisional, 4),
            "Q_final": round(self.Q_final, 4) if self.Q_final is not None else None,
            "Q_effective": round(self.Q_final if self.Q_final is not None else self.Q_provisional, 4),
            "is_provisional": self.is_provisional,
            "bandit_reward_emitted": round(self.bandit_reward_emitted, 4),
            "feedback_timestamp": self.feedback_timestamp,
            "reward_version": self.reward_version,
        }


class FeedbackManager:
    """Maintains the quality ledger and emits isolated domain bandit rewards."""

    def __init__(self, router: DualTrackRouter):
        self.router = router
        self.records: dict[str, QualityRecord] = {}

    def register_response(
        self,
        response_id: str,
        request_id: str,
        session_id: str,
        domain: str,
        track: str,
        arm: int,
        policy_path: str,
        model_id: str,
        G: float,
        V: float,
        emit_initial_reward: bool = True,
    ) -> QualityRecord:
        # Provisional Q uses ONLY observed automated signals (never fabricates O/A/U)
        q_prov = (0.30 * G + 0.25 * V) / 0.55
        # Initial reward strictly constrained by G and V
        reward = min(G, V) if (G < 0.7 or V < 0.7) else (0.55 * G + 0.45 * V)

        rec = QualityRecord(
            response_id=response_id,
            request_id=request_id,
            session_id=session_id,
            domain=domain,
            track=track,
            arm=arm,
            policy_path=policy_path,
            model_id=model_id,
            G=G,
            V=V,
            O=None,
            A=None,
            U=None,
            Q_provisional=round(q_prov, 4),
            Q_final=None,
            is_provisional=True,
            bandit_reward_emitted=round(reward, 4),
        )
        self.records[response_id] = rec
        if emit_initial_reward and track in ("SCIENTIFIC", "GENERALISED"):
            self.router.update_reward(
                track=track,
                arm=arm,
                reward=reward,
                metadata={"response_id": response_id, "phase": "automated_gv"},
            )
        return rec

    def record_feedback(
        self,
        response_id: str,
        originality: int | None = None,
        articulation: int | None = None,
        perceived_accuracy: int | None = None,
    ) -> QualityRecord:
        if response_id not in self.records:
            raise KeyError(f"Unknown response_id: {response_id!r}")
        rec = self.records[response_id]

        # Preserve None (NULL) for omitted fields
        if originality is not None:
            normalize_rating(originality)
            rec.O = int(originality)
        if articulation is not None:
            normalize_rating(articulation)
            rec.A = int(articulation)
        if perceived_accuracy is not None:
            normalize_rating(perceived_accuracy)
            rec.U = int(perceived_accuracy)

        rec.feedback_timestamp = _dt.datetime.now(_dt.timezone.utc).isoformat()

        o_norm = normalize_rating(rec.O)
        a_norm = normalize_rating(rec.A)
        u_norm = normalize_rating(rec.U)

        if o_norm is not None and a_norm is not None and u_norm is not None:
            rec.Q_final = round(
                0.30 * rec.G + 0.15 * o_norm + 0.15 * a_norm + 0.15 * u_norm + 0.25 * rec.V,
                4,
            )
            rec.is_provisional = False
        else:
            # Compute partial provisional weighted average ONLY over present components
            num = 0.30 * rec.G + 0.25 * rec.V
            den = 0.55
            if o_norm is not None:
                num += 0.15 * o_norm
                den += 0.15
            if a_norm is not None:
                num += 0.15 * a_norm
                den += 0.15
            if u_norm is not None:
                num += 0.15 * u_norm
                den += 0.15
            rec.Q_provisional = round(num / den, 4)
            rec.Q_final = None
            rec.is_provisional = True

        # Satisfaction can refine reward ONLY when automated factuality/groundedness passed
        effective_q = rec.Q_final if rec.Q_final is not None else rec.Q_provisional
        if rec.G >= 0.70 and rec.V >= 0.70:
            reward = effective_q
        else:
            # Safety/factuality constraint: high user rating cannot reward an ungrounded response
            reward = min(rec.G, rec.V)

        rec.bandit_reward_emitted = round(reward, 4)
        if rec.track in ("SCIENTIFIC", "GENERALISED"):
            self.router.update_reward(
                track=rec.track,
                arm=rec.arm,
                reward=reward,
                metadata={"response_id": response_id, "phase": "user_feedback"},
            )
        return rec

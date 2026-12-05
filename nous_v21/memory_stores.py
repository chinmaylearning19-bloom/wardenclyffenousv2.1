"""
memory_stores.py — Strictly Separated Scientific & Generalised Memory Stores

Implements Decision 3 (Section 1.1, Section 10, AC-20, AC-21):
  - `ScientificMemoryStore`: subjects, quantities/units, equations, derivations,
    theorem references, open problems, hypotheses, preferred Feynman level.
  - `GeneralisedMemoryStore`: tasks/objectives, conversational preferences,
    prior commitments, open follow-ups.

Enforces zero cross-track write contamination: a scientific fact is NEVER
written into GeneralisedMemoryStore, and generalised chatter never mutates
ScientificMemoryStore.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field


class MemoryIsolationError(PermissionError):
    """Raised on attempted cross-track memory write contamination."""


@dataclass
class MemoryTurn:
    request_id: str
    role: str
    content: str
    track: str
    metadata: dict = field(default_factory=dict)


class ScientificMemoryStore:
    """Isolated memory store for scientific context."""

    TRACK = "SCIENTIFIC"

    def __init__(self):
        self.turns: list[MemoryTurn] = []
        self.equations: list[str] = []
        self.theorem_refs: list[str] = []
        self.units_in_scope: list[str] = []
        self.open_problems: list[str] = []
        self.preferred_feynman_level: int = 2
        self.last_subject: str = ""
        self.last_subtopics: list[str] = []

    def record_turn(
        self,
        request_id: str,
        role: str,
        content: str,
        track: str,
        equations: list[str] | None = None,
        theorem_refs: list[str] | None = None,
        units: list[str] | None = None,
        feynman_level: int | None = None,
        subject: str | None = None,
        subtopics: list[str] | None = None,
    ):
        if track != self.TRACK:
            raise MemoryIsolationError(
                f"Cross-track write blocked: cannot write {track!r} payload into ScientificMemoryStore."
            )
        self.turns.append(MemoryTurn(request_id=request_id, role=role, content=content, track=self.TRACK))
        if equations:
            for eq in equations:
                if eq not in self.equations:
                    self.equations.append(eq)
        if theorem_refs:
            for ref in theorem_refs:
                if ref not in self.theorem_refs:
                    self.theorem_refs.append(ref)
        if units:
            for u in units:
                if u not in self.units_in_scope:
                    self.units_in_scope.append(u)
        if feynman_level in (1, 2, 3, 4):
            self.preferred_feynman_level = int(feynman_level)
        if subject:
            self.last_subject = subject
        if subtopics:
            self.last_subtopics = list(subtopics)

    def retrieve_context(self, max_turns: int = 4) -> dict:
        return {
            "track": self.TRACK,
            "recent_turns": [
                {"role": t.role, "content": t.content[:300]}
                for t in self.turns[-max_turns:]
            ],
            "equations": list(self.equations[-5:]),
            "theorem_refs": list(self.theorem_refs[-6:]),
            "units_in_scope": list(self.units_in_scope[-5:]),
            "open_problems": list(self.open_problems[-3:]),
            "preferred_feynman_level": self.preferred_feynman_level,
            "last_subject": self.last_subject,
        }


class GeneralisedMemoryStore:
    """Isolated memory store for general assistant context."""

    TRACK = "GENERALISED"

    def __init__(self):
        self.turns: list[MemoryTurn] = []
        self.active_tasks: list[str] = []
        self.preferences: dict[str, str] = {}
        self.open_followups: list[str] = []
        self.last_subject: str = ""

    def record_turn(
        self,
        request_id: str,
        role: str,
        content: str,
        track: str,
        active_task: str | None = None,
        followup: str | None = None,
        subject: str | None = None,
        contains_scientific_fact: bool = False,
    ):
        if track != self.TRACK or contains_scientific_fact:
            raise MemoryIsolationError(
                "Cross-track write blocked: scientific facts/turns cannot be written into GeneralisedMemoryStore."
            )
        self.turns.append(MemoryTurn(request_id=request_id, role=role, content=content, track=self.TRACK))
        if active_task and active_task not in self.active_tasks:
            self.active_tasks.append(active_task)
        if followup and followup not in self.open_followups:
            self.open_followups.append(followup)
        if subject:
            self.last_subject = subject

    def retrieve_context(self, max_turns: int = 4) -> dict:
        return {
            "track": self.TRACK,
            "recent_turns": [
                {"role": t.role, "content": t.content[:300]}
                for t in self.turns[-max_turns:]
            ],
            "active_tasks": list(self.active_tasks[-3:]),
            "preferences": copy.deepcopy(self.preferences),
            "open_followups": list(self.open_followups[-3:]),
            "last_subject": self.last_subject,
        }

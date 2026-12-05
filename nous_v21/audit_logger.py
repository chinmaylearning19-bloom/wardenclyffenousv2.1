"""
audit_logger.py — Append-Only Immutable Audit & Trace Logger (with PII Redaction)

Records route decisions, classifier outputs, model config, feedback, promotions,
supersessions, and rollbacks with trace_id/request_id/session_id (Section 11.2, AC-22).
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
import uuid
from dataclasses import dataclass, field


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b")
_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")


def redact_pii(value):
    """Recursively redact emails, phone numbers, and API keys from log payloads."""
    if isinstance(value, str):
        s = _API_KEY_RE.sub("[REDACTED_API_KEY]", value)
        s = _EMAIL_RE.sub("[REDACTED_EMAIL]", s)
        s = _PHONE_RE.sub("[REDACTED_PHONE]", s)
        return s
    if isinstance(value, dict):
        return {k: redact_pii(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_pii(v) for v in value]
    return value


@dataclass(frozen=True)
class AuditEvent:
    event_id: str
    timestamp: str
    event_type: str
    trace_id: str
    session_id: str
    request_id: str
    payload: dict = field(default_factory=dict)


class AuditLogger:
    """Append-only audit trail. Existing entries cannot be mutated or deleted."""

    def __init__(self, log_file: str | None = None):
        self._events: list[AuditEvent] = []
        self.log_file = log_file

    def log(
        self,
        event_type: str,
        payload: dict,
        trace_id: str = "",
        session_id: str = "",
        request_id: str = "",
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=f"aud_{uuid.uuid4().hex[:12]}",
            timestamp=_dt.datetime.now(_dt.timezone.utc).isoformat(),
            event_type=event_type,
            trace_id=trace_id,
            session_id=session_id,
            request_id=request_id,
            payload=redact_pii(copy.deepcopy(payload)),
        )
        self._events.append(event)
        if self.log_file:
            try:
                os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "event_id": event.event_id,
                                "timestamp": event.timestamp,
                                "event_type": event.event_type,
                                "trace_id": event.trace_id,
                                "session_id": event.session_id,
                                "request_id": event.request_id,
                                "payload": event.payload,
                            }
                        )
                        + "\n"
                    )
            except Exception:
                pass
        return event

    def list_events(self, event_type: str | None = None, limit: int = 100) -> list[dict]:
        events = self._events
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return [
            {
                "event_id": e.event_id,
                "timestamp": e.timestamp,
                "event_type": e.event_type,
                "trace_id": e.trace_id,
                "session_id": e.session_id,
                "request_id": e.request_id,
                "payload": copy.deepcopy(e.payload),
            }
            for e in events[-limit:]
        ]

    def __len__(self) -> int:
        return len(self._events)

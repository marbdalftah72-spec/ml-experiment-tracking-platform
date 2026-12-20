"""Append-only audit event log."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .utils import new_id, now_ts


@dataclass
class AuditEvent:
    id: str
    action: str
    entity_type: str
    entity_id: str
    detail: str = ""
    timestamp: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditEvent":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class AuditLog:
    def __init__(self, events: list[AuditEvent] | None = None, enabled: bool = True):
        self.events: list[AuditEvent] = list(events or [])
        self.enabled = enabled

    def record(self, action: str, entity_type: str, entity_id: str,
               detail: str = "") -> AuditEvent | None:
        if not self.enabled:
            return None
        event = AuditEvent(id=new_id("evt"), action=action,
                           entity_type=entity_type, entity_id=entity_id,
                           detail=detail)
        self.events.append(event)
        return event

    def for_entity(self, entity_id: str) -> list[AuditEvent]:
        return [e for e in self.events if e.entity_id == entity_id]

    def by_action(self, action: str) -> list[AuditEvent]:
        return [e for e in self.events if e.action == action]

    def recent(self, limit: int = 20) -> list[AuditEvent]:
        return self.events[-limit:] if limit > 0 else []

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.events]

    @classmethod
    def from_list(cls, data: list[dict[str, Any]], enabled: bool = True) -> "AuditLog":
        return cls([AuditEvent.from_dict(d) for d in data], enabled=enabled)

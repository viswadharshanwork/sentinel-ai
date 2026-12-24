"""Typed approval records used by the terminal and LangGraph workflow."""

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class ApprovalStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ApprovalRequest:
    approval_id: str
    tool: str
    arguments: dict[str, Any]
    description: str
    risk_level: str
    created_at: datetime
    expires_at: datetime
    status: ApprovalStatus

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["created_at"] = self.created_at.isoformat()
        result["expires_at"] = self.expires_at.isoformat()
        result["status"] = self.status.value
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ApprovalRequest":
        return cls(
            approval_id=value["approval_id"], tool=value["tool"], arguments=value["arguments"],
            description=value["description"], risk_level=value["risk_level"],
            created_at=datetime.fromisoformat(value["created_at"]),
            expires_at=datetime.fromisoformat(value["expires_at"]),
            status=ApprovalStatus(value["status"]),
        )

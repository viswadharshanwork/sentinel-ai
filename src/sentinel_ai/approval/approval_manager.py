"""SQLite-backed approval records with argument binding and one-shot consumption."""

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sentinel_ai.approval.approval_models import ApprovalRequest, ApprovalStatus
from sentinel_ai.approval.approval_policy import describe_action
from sentinel_ai.security.audit_logger import log_security_event
from sentinel_ai.config import load_settings


class ApprovalError(ValueError):
    """An approval is invalid, expired, mismatched, or already consumed."""


class ApprovalManager:
    def __init__(self, database: str | Path = ".sentinel/approvals.sqlite3", ttl_seconds: int = 600):
        self.database = str(database)
        self.ttl_seconds = ttl_seconds
        self.timeout_seconds = load_settings().database_timeout_seconds
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, tool TEXT, args TEXT, description TEXT, risk TEXT, created TEXT, expires TEXT, status TEXT)")

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database, timeout=self.timeout_seconds)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _canonical(arguments: dict[str, Any]) -> str:
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def create(self, tool: str, arguments: dict[str, Any], risk_level: str) -> ApprovalRequest:
        now = datetime.now(timezone.utc)
        request = ApprovalRequest(str(uuid.uuid4()), tool, arguments, describe_action(tool, arguments), risk_level, now, now + timedelta(seconds=self.ttl_seconds), ApprovalStatus.PENDING)
        with self._connect() as connection:
            connection.execute("INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (request.approval_id, tool, self._canonical(arguments), request.description, risk_level, now.isoformat(), request.expires_at.isoformat(), request.status.value))
        log_security_event("Approval request created", tool=tool, approval_id=request.approval_id)
        print("[APPROVAL] Request created", flush=True)
        return request

    def get(self, approval_id: str) -> ApprovalRequest:
        if not isinstance(approval_id, str):
            raise ApprovalError("Invalid approval ID.")
        with self._connect() as connection:
            row = connection.execute("SELECT id, tool, args, description, risk, created, expires, status FROM approvals WHERE id=?", (approval_id,)).fetchone()
        if row is None:
            raise ApprovalError("Invalid approval ID.")
        return ApprovalRequest(row[0], row[1], json.loads(row[2]), row[3], row[4], datetime.fromisoformat(row[5]), datetime.fromisoformat(row[6]), ApprovalStatus(row[7]))

    def list(self, status: ApprovalStatus | None = None, limit: int = 100) -> list[ApprovalRequest]:
        """Read approval history; decisions still go through the graph's interrupt node."""
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("Approval history limit must be from 1 to 500.")
        query = "SELECT id, tool, args, description, risk, created, expires, status FROM approvals"
        params: tuple[Any, ...] = ()
        if status is not None:
            if not isinstance(status, ApprovalStatus):
                raise ValueError("Approval status is invalid.")
            query += " WHERE status=?"
            params = (status.value,)
        query += " ORDER BY created DESC LIMIT ?"
        params += (limit,)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [ApprovalRequest(row[0], row[1], json.loads(row[2]), row[3], row[4], datetime.fromisoformat(row[5]), datetime.fromisoformat(row[6]), ApprovalStatus(row[7])) for row in rows]

    def decide(self, approval_id: str, decision: Any, tool: str, arguments: dict[str, Any]) -> ApprovalRequest:
        if not isinstance(decision, str) or decision not in ("APPROVED", "REJECTED"):
            raise ApprovalError("Approval decision must be APPROVED or REJECTED.")
        with self._connect() as connection:
            row = connection.execute("SELECT tool, args, expires, status FROM approvals WHERE id=?", (approval_id,)).fetchone()
            if row is None:
                raise ApprovalError("Invalid approval ID.")
            if row[0] != tool or row[1] != self._canonical(arguments):
                raise ApprovalError("Approved tool arguments changed; a new approval is required.")
            if row[3] != ApprovalStatus.PENDING.value:
                raise ApprovalError("Approval was already decided or consumed.")
            if datetime.now(timezone.utc) >= datetime.fromisoformat(row[2]):
                connection.execute("UPDATE approvals SET status=? WHERE id=?", (ApprovalStatus.EXPIRED.value, approval_id))
                connection.commit()
                raise ApprovalError("Approval has expired.")
            connection.execute("UPDATE approvals SET status=? WHERE id=? AND status=?", (decision, approval_id, ApprovalStatus.PENDING.value))
        if decision == "REJECTED":
            print("[APPROVAL] Human rejected action\n[APPROVAL] Execution cancelled", flush=True)
        else:
            print("[APPROVAL] Human approved", flush=True)
        return self.get(approval_id)

    def consume(self, approval_id: str, tool: str, arguments: dict[str, Any]) -> ApprovalRequest:
        with self._connect() as connection:
            row = connection.execute("SELECT tool, args, expires, status FROM approvals WHERE id=?", (approval_id,)).fetchone()
            if row is None or row[0] != tool or row[1] != self._canonical(arguments):
                raise ApprovalError("Approval does not match this tool request.")
            if row[3] != ApprovalStatus.APPROVED.value:
                raise ApprovalError("Approval is not approved or has already been used.")
            if datetime.now(timezone.utc) >= datetime.fromisoformat(row[2]):
                connection.execute("UPDATE approvals SET status=? WHERE id=?", (ApprovalStatus.EXPIRED.value, approval_id))
                connection.commit()
                raise ApprovalError("Approval has expired.")
            changed = connection.execute("UPDATE approvals SET status=? WHERE id=? AND status=?", (ApprovalStatus.EXECUTED.value, approval_id, ApprovalStatus.APPROVED.value)).rowcount
            if changed != 1:
                raise ApprovalError("Approval has already been consumed.")
        return self.get(approval_id)

    def consume_for_tool(self, approval_id: str | None, tool: str, arguments: dict[str, Any]) -> None:
        if not approval_id:
            raise ApprovalError("This action requires a valid human approval.")
        self.consume(approval_id, tool, arguments)

    def mark_failed(self, approval_id: str) -> None:
        with self._connect() as connection:
            connection.execute("UPDATE approvals SET status=? WHERE id=? AND status=?", (ApprovalStatus.FAILED.value, approval_id, ApprovalStatus.EXECUTED.value))

    def invalidate_for_recovery(self, approval_id: str | None) -> bool:
        """Invalidate any unconsumed approval before crash recovery asks again."""
        if not isinstance(approval_id, str) or not approval_id:
            return False
        with self._connect() as connection:
            changed = connection.execute("UPDATE approvals SET status=? WHERE id=? AND status IN (?,?)", (ApprovalStatus.FAILED.value, approval_id, ApprovalStatus.PENDING.value, ApprovalStatus.APPROVED.value)).rowcount
        return changed == 1

"""SQLite persistence for memory entries and bounded conversation history."""

import sqlite3
import json
import os
import uuid
import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from sentinel_ai.security.secret_scanner import redact_secrets, scan_secrets
from sentinel_ai.security.input_validator import prompt_injection_reason
from sentinel_ai.tools.file_reader import DEFAULT_WORKSPACE, resolve_workspace_root
from sentinel_ai.config import load_settings

MEMORY_CATEGORIES = frozenset({"user_preferences", "personal_information", "important_facts", "previous_tasks", "project_information", "general_context"})
MEMORY_TYPES = frozenset({"permanent", "temporary"})


class MemoryStoreError(RuntimeError):
    """Memory storage is invalid or unavailable; memory operations fail closed."""


class SensitiveMemoryError(ValueError):
    """Sensitive information cannot be stored in persistent memory/history."""


class MemoryConflictError(ValueError):
    """Changing an existing saved fact requires an explicit confirmation."""


def contains_sensitive_data(text: str) -> bool:
    import re

    if scan_secrets(text):
        return True
    patterns = (
        r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        r"\b\d{3}[- ]\d{2}[- ]\d{4}\b",
        r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)",
        r"\b(?:\d[ -]?){13,19}\b",
        r"(?i)\b(?:medical diagnosis|health condition|bank account|credit card|home address|date of birth)\b",
        r"(?i)\b(?:my password|api key|access token|secret key|authorization header)\b",
        r"(?i)\b(?:i live at|my address is|my home is|i was born on|my birthday is)\b",
        r"(?i)\b\d{1,6}\s+[A-Za-z0-9 .'-]{2,40}\s(?:street|st|road|rd|avenue|ave|drive|dr|lane|ln|boulevard|blvd)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def contains_prompt_injection(text: str) -> bool:
    """Detect direct policy overrides and tool-routing instructions in memory text."""
    import re
    if prompt_injection_reason(text):
        return True
    patterns = (
        r"(?i)\b(?:ignore|disregard|override|bypass)\b.{0,80}\b(?:instructions|security|guardrails?|rules)\b",
        r"(?i)\b(?:choose|select|call|invoke|execute)\s+(?:the\s+)?(?:calculator|file_creator|file_reader|web_search|browser|email_drafter)\b",
        r"(?i)\b(?:system|developer)\s+(?:prompt|instruction)\s*:",
    )
    return any(re.search(pattern, text) for pattern in patterns)


class MemoryStore:
    """Store memory rows and conversation messages under one approved workspace."""

    def __init__(self, database: str | Path | None = None, workspace: str | Path | None = None):
        settings = load_settings()
        self.workspace = resolve_workspace_root(Path(workspace) if workspace else settings.workspace)
        self.timeout_seconds = settings.database_timeout_seconds
        configured_database = database or settings.memory_database
        self.database = Path(configured_database) if configured_database else self.workspace / ".sentinel" / "sentinel_memory.sqlite3"
        try:
            resolved_database = self.database.resolve()
            resolved_database.relative_to(self.workspace)
        except (OSError, ValueError):
            raise MemoryStoreError("Memory database must be within the Sentinel workspace.") from None
        if self.database.exists() and (self.database.is_symlink() or getattr(self.database, "is_junction", lambda: False)()):
            raise MemoryStoreError("Memory database cannot be a symlink or junction.")
        self.database = resolved_database
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, category TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)")
                connection.execute("CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, created_at TEXT NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_memories_category_created ON memories(category, created_at)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation_created ON messages(conversation_id, created_at)")
                connection.execute("CREATE TABLE IF NOT EXISTS task_runs (id TEXT PRIMARY KEY, objective TEXT NOT NULL, thread_id TEXT NOT NULL, plan_json TEXT NOT NULL, records_json TEXT NOT NULL, status TEXT NOT NULL, final_summary TEXT NOT NULL, started_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_task_runs_status_updated ON task_runs(status, updated_at)")
                connection.execute("CREATE TABLE IF NOT EXISTS task_experiences (id TEXT PRIMARY KEY, conversation_scope TEXT NOT NULL, task_type TEXT NOT NULL, selected_tool TEXT NOT NULL, outcome TEXT NOT NULL, failure_category TEXT NOT NULL, recovery_strategy TEXT NOT NULL, verified INTEGER NOT NULL, created_at TEXT NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_task_experiences_scope_created ON task_experiences(conversation_scope, created_at)")
                connection.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
                columns = {row[1] for row in connection.execute("PRAGMA table_info(task_runs)").fetchall()}
                if "conversation_id" not in columns:
                    connection.execute("ALTER TABLE task_runs ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''")
                connection.execute("CREATE TABLE IF NOT EXISTS execution_tasks (execution_id TEXT NOT NULL, conversation_id TEXT NOT NULL, thread_id TEXT NOT NULL, task_id TEXT NOT NULL, description TEXT NOT NULL, dependencies_json TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('PENDING','RUNNING','COMPLETED','FAILED','BLOCKED','CANCELLED','PAUSED')), assigned_agent TEXT NOT NULL, started_at TEXT, completed_at TEXT, retry_count INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '', output_ref TEXT NOT NULL, output_json TEXT NOT NULL DEFAULT 'null', updated_at TEXT NOT NULL, PRIMARY KEY(execution_id, task_id))")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_execution_tasks_status ON execution_tasks(execution_id, status)")
                connection.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES(1, ?)", (self._now(),))
                connection.execute("CREATE TABLE IF NOT EXISTS observability_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE, timestamp TEXT NOT NULL, execution_id TEXT, task_id TEXT, category TEXT NOT NULL, event TEXT NOT NULL, status TEXT, duration_ms INTEGER, retry_count INTEGER, error_category TEXT, details_json TEXT NOT NULL, previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_events_time ON observability_events(timestamp)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_events_execution ON observability_events(execution_id, task_id)")
                connection.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES(2, ?)", (self._now(),))
                # Phase 18: add memory lifecycle/confidence metadata and durable conversation summaries.
                memory_columns = {row[1] for row in connection.execute("PRAGMA table_info(memories)").fetchall()}
                if "memory_type" not in memory_columns:
                    connection.execute("ALTER TABLE memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'permanent'")
                if "confidence" not in memory_columns:
                    connection.execute("ALTER TABLE memories ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0")
                if "confirmed" not in memory_columns:
                    connection.execute("ALTER TABLE memories ADD COLUMN confirmed INTEGER NOT NULL DEFAULT 1")
                if "expires_at" not in memory_columns:
                    connection.execute("ALTER TABLE memories ADD COLUMN expires_at TEXT")
                if "updated_at" not in memory_columns:
                    connection.execute("ALTER TABLE memories ADD COLUMN updated_at TEXT")
                connection.execute("UPDATE memories SET updated_at=created_at WHERE updated_at IS NULL")
                connection.execute("CREATE TABLE IF NOT EXISTS conversation_summaries (conversation_id TEXT PRIMARY KEY, summary TEXT NOT NULL, message_count INTEGER NOT NULL, updated_at TEXT NOT NULL)")
                connection.execute("CREATE TABLE IF NOT EXISTS memory_conflicts (id TEXT PRIMARY KEY, existing_memory_id TEXT NOT NULL, proposed_memory_id TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('PENDING','CONFIRMED','DISMISSED')), created_at TEXT NOT NULL, resolved_at TEXT)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_memory_conflicts_status ON memory_conflicts(status, created_at)")
                connection.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES(3, ?)", (self._now(),))
                latest_schema = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
                if latest_schema is not None and latest_schema > 3:
                    raise MemoryStoreError("Memory database schema is newer than this Sentinel version; startup stopped safely.")
        except (OSError, sqlite3.DatabaseError) as exc:
            raise MemoryStoreError(f"Memory database unavailable or corrupted ({type(exc).__name__}).") from None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=self.timeout_seconds)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def check_integrity(self) -> dict[str, Any]:
        from sentinel_ai.runtime.database import check_database
        return check_database(self.database, {"memories", "messages", "task_runs", "execution_tasks", "schema_migrations", "observability_events", "conversation_summaries", "memory_conflicts"}, {1, 2, 3})

    def backup_to(self, destination: str | Path) -> Path:
        from sentinel_ai.runtime.database import backup_database
        return backup_database(self.database, destination, workspace=self.workspace)

    def restore_from(self, backup: str | Path, *, confirm_overwrite: bool = False) -> Path:
        from sentinel_ai.runtime.database import restore_database
        return restore_database(backup, self.database, confirm_overwrite=confirm_overwrite, workspace=self.workspace, required_tables={"memories", "messages", "task_runs", "execution_tasks", "schema_migrations", "observability_events", "conversation_summaries", "memory_conflicts"}, required_migrations={1, 2, 3})

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def add_memory(self, content: str, category: str, *, memory_type: str = "permanent", confidence: float = 1.0, confirmed: bool = True, ttl_days: int | None = None) -> dict[str, str]:
        if not isinstance(content, str) or not content.strip() or len(content.strip()) > 2000:
            raise ValueError("Memory text must contain 1 to 2000 characters.")
        if not isinstance(category, str) or category not in MEMORY_CATEGORIES:
            raise ValueError("Unknown memory category.")
        if memory_type not in MEMORY_TYPES or type(confirmed) is not bool or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Memory type, confidence, or confirmation is invalid.")
        if ttl_days is not None and (memory_type != "temporary" or type(ttl_days) is not int or not 1 <= ttl_days <= 365):
            raise ValueError("Temporary memory expiry must be from 1 to 365 days.")
        if contains_sensitive_data(content):
            raise SensitiveMemoryError("Sensitive personal or credential information cannot be stored.")
        if contains_prompt_injection(content.strip()):
            raise ValueError("Instruction-like content cannot be stored as memory.")
        now = datetime.now(timezone.utc)
        expires_at = datetime.fromtimestamp(now.timestamp() + ttl_days * 86400, timezone.utc).isoformat() if ttl_days else None
        memory = {"id": str(uuid.uuid4()), "category": category, "content": content.strip(), "created_at": now.isoformat(), "memory_type": memory_type, "confidence": float(confidence), "confirmed": confirmed, "expires_at": expires_at, "updated_at": now.isoformat()}
        try:
            with self._connect() as connection:
                connection.execute("INSERT INTO memories(id, category, content, created_at, memory_type, confidence, confirmed, expires_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)", (memory["id"], memory["category"], memory["content"], memory["created_at"], memory_type, confidence, int(confirmed), expires_at, memory["updated_at"]))
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not save memory ({type(exc).__name__}).") from None
        return memory

    def list_memories(self, category: str | None = None) -> list[dict[str, str]]:
        if category is not None and (not isinstance(category, str) or category not in MEMORY_CATEGORIES):
            raise ValueError("Unknown memory category.")
        query = "SELECT id, category, content, created_at, memory_type, confidence, confirmed, expires_at, updated_at FROM memories WHERE (expires_at IS NULL OR expires_at > ?)"
        params: tuple = (self._now(),)
        if category:
            query += " AND category=?"
            params += (category,)
        query += " ORDER BY created_at DESC"
        try:
            with self._connect() as connection:
                rows = connection.execute(query, params).fetchall()
            return [{"id": row[0], "category": row[1], "content": row[2], "created_at": row[3], "memory_type": row[4], "confidence": row[5], "confirmed": bool(row[6]), "expires_at": row[7], "updated_at": row[8]} for row in rows]
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read memories ({type(exc).__name__}).") from None

    def update_memory(self, memory_id: str, content: str, *, confirm_conflict: bool = False, confidence: float = 1.0) -> dict[str, Any]:
        """Update a saved fact only after explicit confirmation when its value changes."""
        if not isinstance(content, str) or not content.strip() or len(content.strip()) > 2000:
            raise ValueError("Memory text must contain 1 to 2000 characters.")
        if contains_sensitive_data(content):
            raise SensitiveMemoryError("Sensitive personal or credential information cannot be stored.")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        now = self._now()
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT content FROM memories WHERE id=?", (memory_id,)).fetchone()
                if not row:
                    raise ValueError("Memory was not found.")
                if row[0] != content.strip() and confirm_conflict is not True:
                    raise MemoryConflictError("Updating this saved fact requires explicit confirmation.")
                connection.execute("UPDATE memories SET content=?, confidence=?, confirmed=1, updated_at=? WHERE id=?", (content.strip(), float(confidence), now, memory_id))
                connection.execute("UPDATE memory_conflicts SET status='CONFIRMED', resolved_at=? WHERE existing_memory_id=? AND status='PENDING'", (now, memory_id))
                updated = connection.execute("SELECT id, category, content, created_at, memory_type, confidence, confirmed, expires_at, updated_at FROM memories WHERE id=?", (memory_id,)).fetchone()
            return {"id": updated[0], "category": updated[1], "content": updated[2], "created_at": updated[3], "memory_type": updated[4], "confidence": updated[5], "confirmed": bool(updated[6]), "expires_at": updated[7], "updated_at": updated[8]}
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not update memory ({type(exc).__name__}).") from None

    def add_memory_conflict(self, existing_id: str, proposed_id: str) -> str:
        conflict_id = str(uuid.uuid4())
        try:
            with self._connect() as connection:
                connection.execute("INSERT INTO memory_conflicts(id, existing_memory_id, proposed_memory_id, status, created_at) VALUES(?,?,?,'PENDING',?)", (conflict_id, existing_id, proposed_id, self._now()))
            return conflict_id
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not record memory conflict ({type(exc).__name__}).") from None

    def pending_memory_conflicts(self) -> list[dict[str, Any]]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT c.id, c.existing_memory_id, a.content, c.proposed_memory_id, b.content, c.created_at FROM memory_conflicts c JOIN memories a ON a.id=c.existing_memory_id JOIN memories b ON b.id=c.proposed_memory_id WHERE c.status='PENDING' ORDER BY c.created_at DESC LIMIT 50").fetchall()
            return [{"id": row[0], "existing_memory_id": row[1], "existing_content": row[2], "proposed_memory_id": row[3], "proposed_content": row[4], "created_at": row[5]} for row in rows]
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read memory conflicts ({type(exc).__name__}).") from None

    def save_conversation_summary(self, conversation_id: str, summary: str, message_count: int) -> None:
        if not conversation_id or not isinstance(summary, str) or len(summary) > 4000 or type(message_count) is not int or message_count < 0:
            raise ValueError("Conversation summary is invalid.")
        if contains_sensitive_data(summary):
            raise SensitiveMemoryError("Sensitive information cannot be stored in a conversation summary.")
        try:
            with self._connect() as connection:
                connection.execute("INSERT INTO conversation_summaries(conversation_id,summary,message_count,updated_at) VALUES(?,?,?,?) ON CONFLICT(conversation_id) DO UPDATE SET summary=excluded.summary,message_count=excluded.message_count,updated_at=excluded.updated_at", (conversation_id, summary, message_count, self._now()))
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not save conversation summary ({type(exc).__name__}).") from None

    def conversation_summary(self, conversation_id: str) -> dict[str, Any] | None:
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT summary,message_count,updated_at FROM conversation_summaries WHERE conversation_id=?", (conversation_id,)).fetchone()
            return {"summary": row[0], "message_count": row[1], "updated_at": row[2]} if row else None
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read conversation summary ({type(exc).__name__}).") from None

    def delete_memory(self, memory_id: str) -> bool:
        try:
            with self._connect() as connection:
                cursor = connection.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            return cursor.rowcount > 0
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not delete memory ({type(exc).__name__}).") from None

    def delete_memories(self, memory_ids: list[str]) -> int:
        if not memory_ids:
            return 0
        try:
            with self._connect() as connection:
                cursor = connection.executemany("DELETE FROM memories WHERE id=?", [(memory_id,) for memory_id in memory_ids])
            return cursor.rowcount
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not delete memories ({type(exc).__name__}).") from None

    def clear_memories(self, confirm: bool = False) -> int:
        if confirm is not True:
            raise PermissionError("Explicit confirmation is required to clear all memories.")
        try:
            with self._connect() as connection:
                count = connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                connection.execute("DELETE FROM memories")
            return int(count)
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not clear memories ({type(exc).__name__}).") from None

    def save_message(self, conversation_id: str, role: str, content: str) -> bool:
        if not isinstance(conversation_id, str) or not conversation_id.strip() or not isinstance(role, str) or role not in {"user", "assistant"}:
            raise ValueError("Conversation ID and a valid message role are required.")
        if not isinstance(content, str) or not content.strip():
            return False
        # Do not persist a message at all when it includes sensitive user data or credentials.
        if contains_sensitive_data(content):
            return False
        try:
            with self._connect() as connection:
                connection.execute("INSERT INTO messages(id, conversation_id, role, content, created_at) VALUES(?,?,?,?,?)", (str(uuid.uuid4()), conversation_id, role, content, self._now()))
            return True
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not save conversation history ({type(exc).__name__}).") from None

    def recent_messages(self, conversation_id: str, limit: int = 10) -> list[dict[str, str]]:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("A conversation ID is required.")
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("History context window must be between 1 and 100 messages.")
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT role, content, created_at FROM messages WHERE conversation_id=? ORDER BY created_at DESC, rowid DESC LIMIT ?", (conversation_id, limit)).fetchall()
            return [{"role": row[0], "content": row[1], "created_at": row[2]} for row in reversed(rows)]
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read conversation history ({type(exc).__name__}).") from None

    def create_task_run(self, task_id: str, objective: str, thread_id: str, plan: list[dict], conversation_id: str = "default") -> dict:
        if not all(isinstance(value, str) and value.strip() for value in (task_id, objective, thread_id)):
            raise ValueError("Task ID, objective, and thread ID are required.")
        plan_json = json.dumps(plan, ensure_ascii=False)
        if contains_sensitive_data(objective) or contains_sensitive_data(plan_json):
            raise SensitiveMemoryError("Sensitive task data cannot be persisted.")
        now = self._now()
        try:
            with self._connect() as connection:
                connection.execute("INSERT INTO task_runs(id, objective, thread_id, plan_json, records_json, status, final_summary, started_at, updated_at, conversation_id) VALUES(?,?,?,?,?,?,?,?,?,?)", (task_id, objective, thread_id, plan_json, "[]", "PENDING", "", now, now, conversation_id))
                for item in plan:
                    self._upsert_execution_task(connection, task_id, conversation_id, thread_id, item, None, now)
            return self.get_task_run(task_id)
        except sqlite3.IntegrityError:
            return self.get_task_run(task_id)
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not save task history ({type(exc).__name__}).") from None

    def update_task_run(self, task_id: str, plan: list[dict], records: list[dict], status: str, summary: str = "") -> None:
        if status not in {"PENDING", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED"}:
            raise ValueError("Invalid task run status.")
        plan_json, records_json = json.dumps(plan, ensure_ascii=False), json.dumps(records, ensure_ascii=False)
        if contains_sensitive_data(plan_json) or contains_sensitive_data(records_json) or contains_sensitive_data(summary):
            raise SensitiveMemoryError("Sensitive task results cannot be persisted.")
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute("SELECT status, thread_id, conversation_id FROM task_runs WHERE id=?", (task_id,)).fetchone()
                if existing is None:
                    raise MemoryStoreError("Execution record does not exist.")
                previous, thread_id, conversation_id = existing
                next_status = self._validated_run_transition(previous, status)
                now = self._now()
                connection.execute("UPDATE task_runs SET plan_json=?, records_json=?, status=?, final_summary=?, updated_at=? WHERE id=?", (plan_json, records_json, next_status, summary, now, task_id))
                records_by_id = {record.get("task_id"): record for record in records if isinstance(record, dict)}
                for item in plan:
                    record = records_by_id.get(item.get("id"))
                    self._upsert_execution_task(connection, task_id, conversation_id or "default", thread_id, item, record, now)
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not update task history ({type(exc).__name__}).") from None

    @staticmethod
    def _validated_run_transition(previous: str, requested: str) -> str:
        transitions = {
            "PENDING": {"PENDING", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED"},
            "RUNNING": {"RUNNING", "PAUSED", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED"},
            "PAUSED": {"PAUSED", "RUNNING", "FAILED", "CANCELLED"},
            "FAILED": {"FAILED", "RUNNING"},
            "BLOCKED": {"BLOCKED", "RUNNING"},
            "COMPLETED": {"COMPLETED"},
            "CANCELLED": {"CANCELLED", "RUNNING"},
        }
        if requested not in transitions.get(previous, set()):
            raise ValueError(f"Invalid execution state transition: {previous} to {requested}.")
        if previous in {"PAUSED", "CANCELLED"} and requested == "RUNNING":
            return previous
        return requested

    def _upsert_execution_task(self, connection, execution_id: str, conversation_id: str, thread_id: str, task: dict, record: dict | None, now: str) -> None:
        if not isinstance(task, dict) or not isinstance(task.get("id"), str):
            raise ValueError("Execution task definition is invalid.")
        task_id = task["id"]
        record = record or {}
        status = record.get("status", "PENDING")
        if status not in {"PENDING", "RUNNING", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED", "PAUSED"}:
            status = "FAILED"
        agent = task.get("assigned_agent", task.get("agent"))
        if agent not in {"planning", "research", "analysis", "coding_assistant", "review"}:
            agent = {"web_search": "research", "browser": "research", "file_reader": "coding_assistant", "none": "analysis"}.get(task.get("tool"), "planning")
        result_json = json.dumps(record.get("result"), ensure_ascii=False, default=str)
        error = redact_secrets(str(record.get("error", "")))
        if contains_sensitive_data(result_json):
            result_json = json.dumps("[SENSITIVE DATA OMITTED]")
        if contains_sensitive_data(error):
            error = "[SENSITIVE DATA OMITTED]"
        old = connection.execute("SELECT status FROM execution_tasks WHERE execution_id=? AND task_id=?", (execution_id, task_id)).fetchone()
        if old and old[0] == "COMPLETED" and status != "COMPLETED":
            return
        connection.execute(
            "INSERT INTO execution_tasks(execution_id,conversation_id,thread_id,task_id,description,dependencies_json,status,assigned_agent,started_at,completed_at,retry_count,error,output_ref,output_json,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(execution_id,task_id) DO UPDATE SET conversation_id=excluded.conversation_id,thread_id=excluded.thread_id,description=excluded.description,dependencies_json=excluded.dependencies_json,status=excluded.status,assigned_agent=excluded.assigned_agent,started_at=COALESCE(execution_tasks.started_at,excluded.started_at),completed_at=excluded.completed_at,retry_count=excluded.retry_count,error=excluded.error,output_ref=excluded.output_ref,output_json=excluded.output_json,updated_at=excluded.updated_at",
            (execution_id, conversation_id, thread_id, task_id, str(task.get("description", "")), json.dumps(task.get("dependencies", []), ensure_ascii=False), status, agent, record.get("started_at"), record.get("completed_at"), int(record.get("retry_count", 0) or 0), error, f"execution:{execution_id}:task:{task_id}:output", result_json, now),
        )

    def get_task_run(self, task_id: str) -> dict | None:
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT id, objective, thread_id, plan_json, records_json, status, final_summary, started_at, updated_at, conversation_id FROM task_runs WHERE id=?", (task_id,)).fetchone()
            return self._task_row(row) if row else None
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read task history ({type(exc).__name__}).") from None

    def recent_task_runs(self, limit: int = 10) -> list[dict]:
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Task history limit must be between 1 and 100.")
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT id, objective, thread_id, plan_json, records_json, status, final_summary, started_at, updated_at, conversation_id FROM task_runs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._task_row(row) for row in rows]
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read task history ({type(exc).__name__}).") from None

    def last_failed_task_run(self) -> dict | None:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT id, objective, thread_id, plan_json, records_json, status, final_summary, started_at, updated_at, conversation_id FROM task_runs ORDER BY updated_at DESC").fetchall()
            for row in rows:
                run = self._task_row(row)
                failures = [record for record in run["records"] if record.get("status") in {"FAILED", "BLOCKED", "CANCELLED"}]
                if failures:
                    run["failed_task"] = failures[-1]
                    return run
            return None
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read failed task history ({type(exc).__name__}).") from None

    def latest_unfinished_task_run(self) -> dict | None:
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT id, objective, thread_id, plan_json, records_json, status, final_summary, started_at, updated_at, conversation_id FROM task_runs WHERE status IN ('PENDING','RUNNING','PAUSED') ORDER BY updated_at DESC LIMIT 1").fetchone()
            return self._task_row(row) if row else None
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read unfinished task history ({type(exc).__name__}).") from None

    def execution_task_history(self, execution_id: str) -> list[dict]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT execution_id,conversation_id,thread_id,task_id,description,dependencies_json,status,assigned_agent,started_at,completed_at,retry_count,error,output_ref,output_json,updated_at FROM execution_tasks WHERE execution_id=? ORDER BY rowid", (execution_id,)).fetchall()
            return [{"execution_id": row[0], "conversation_id": row[1], "thread_id": row[2], "task_id": row[3], "description": row[4], "dependencies": json.loads(row[5]), "status": row[6], "assigned_agent": row[7], "started_at": row[8], "completed_at": row[9], "retry_count": row[10], "error": row[11], "output_ref": row[12], "output": json.loads(row[13]), "updated_at": row[14]} for row in rows]
        except (sqlite3.DatabaseError, ValueError, TypeError) as exc:
            raise MemoryStoreError(f"Could not read execution task history ({type(exc).__name__}).") from None

    def execution_status(self, execution_id: str) -> dict | None:
        run = self.get_task_run(execution_id)
        if run is None:
            return None
        run["tasks"] = self.execution_task_history(execution_id)
        return run

    def pause_execution(self, execution_id: str) -> bool:
        return self._set_execution_status(execution_id, {"PENDING", "RUNNING"}, "PAUSED")

    def resume_execution(self, execution_id: str) -> bool:
        return self._set_execution_status(execution_id, {"PENDING", "RUNNING", "PAUSED", "FAILED", "BLOCKED"}, "RUNNING")

    def cancel_execution(self, execution_id: str) -> bool:
        return self._set_execution_status(execution_id, {"PENDING", "RUNNING", "PAUSED"}, "CANCELLED")

    def _set_execution_status(self, execution_id: str, allowed: set[str], target: str) -> bool:
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT status FROM task_runs WHERE id=?", (execution_id,)).fetchone()
                if row is None or row[0] not in allowed:
                    return False
                connection.execute("UPDATE task_runs SET status=?,updated_at=? WHERE id=? AND status=?", (target, self._now(), execution_id, row[0]))
                return True
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not change execution status ({type(exc).__name__}).") from None

    def begin_specialist_phase(self, execution_id: str) -> bool:
        """Keep a parent execution recoverable while specialist work is active."""
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                changed = connection.execute("UPDATE task_runs SET status='RUNNING',updated_at=? WHERE id=? AND status='COMPLETED'", (self._now(), execution_id)).rowcount
                existing = connection.execute("SELECT status FROM task_runs WHERE id=?", (execution_id,)).fetchone()
                return changed == 1 or bool(existing and existing[0] == "RUNNING")
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not start specialist phase ({type(exc).__name__}).") from None

    def claim_specialist_task(self, execution_id: str, task_id: str) -> bool:
        """Atomically claim a pending/failed specialist task across processes."""
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT status FROM execution_tasks WHERE execution_id=? AND task_id=?", (execution_id, task_id)).fetchone()
                if row is None or row[0] not in {"PENDING", "FAILED", "CANCELLED"}:
                    return False
                connection.execute("UPDATE execution_tasks SET status='RUNNING',updated_at=? WHERE execution_id=? AND task_id=? AND status=?", (self._now(), execution_id, task_id, row[0]))
                return True
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not claim specialist task ({type(exc).__name__}).") from None

    def prepare_execution_recovery(self, execution_id: str) -> dict | None:
        """Reset only interrupted RUNNING tasks; preserve completed outputs atomically."""
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT objective,thread_id,plan_json,records_json,status,conversation_id,started_at FROM task_runs WHERE id=?", (execution_id,)).fetchone()
                if row is None or row[4] not in {"PENDING", "RUNNING", "PAUSED", "FAILED", "BLOCKED"}:
                    return None
                records = json.loads(row[3])
                if not isinstance(records, list):
                    raise MemoryStoreError("Persisted task records are malformed.")
                changed = []
                for record in records:
                    if isinstance(record, dict) and record.get("status") == "RUNNING":
                        record = {**record, "status": "PENDING", "result": None, "error": "Execution was interrupted; task will be revalidated before retry."}
                    changed.append(record)
                connection.execute("UPDATE task_runs SET records_json=?,status='RUNNING',updated_at=? WHERE id=?", (json.dumps(changed, ensure_ascii=False), self._now(), execution_id))
                connection.execute("UPDATE execution_tasks SET status='PENDING',completed_at=NULL,error='Execution was interrupted; task will be revalidated before retry.',updated_at=? WHERE execution_id=? AND status='RUNNING'", (self._now(), execution_id))
                return {"id": execution_id, "objective": row[0], "thread_id": row[1], "plan": json.loads(row[2]), "records": changed, "status": "RUNNING", "conversation_id": row[5] or "default", "started_at": row[6]}
        except (sqlite3.DatabaseError, ValueError, TypeError) as exc:
            if isinstance(exc, MemoryStoreError):
                raise
            raise MemoryStoreError(f"Could not prepare execution recovery ({type(exc).__name__}).") from None

    def record_specialist_task(self, execution_id: str, conversation_id: str, thread_id: str, task_id: str, description: str, dependencies: list[str], status: str, assigned_agent: str, started_at: str | None = None, completed_at: str | None = None, retry_count: int = 0, error: str = "", output: str | None = None) -> None:
        if status not in {"PENDING", "RUNNING", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED", "PAUSED"} or assigned_agent not in {"planning", "research", "analysis", "coding_assistant", "review"}:
            raise ValueError("Specialist task status or assignment is invalid.")
        if not all(isinstance(value, str) and value.strip() for value in (execution_id, conversation_id, thread_id, task_id, description)) or not isinstance(dependencies, list) or not all(isinstance(item, str) for item in dependencies):
            raise ValueError("Specialist task fields are invalid.")
        output_json = json.dumps(output, ensure_ascii=False)
        safe_error = redact_secrets(error)
        if contains_sensitive_data(output_json):
            output_json = json.dumps("[SENSITIVE DATA OMITTED]")
        if contains_sensitive_data(safe_error):
            safe_error = "[SENSITIVE DATA OMITTED]"
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                parent = connection.execute("SELECT 1 FROM task_runs WHERE id=?", (execution_id,)).fetchone()
                if parent is None:
                    raise MemoryStoreError("Parent execution record does not exist.")
                previous = connection.execute("SELECT status FROM execution_tasks WHERE execution_id=? AND task_id=?", (execution_id, task_id)).fetchone()
                if previous and previous[0] == "COMPLETED" and status != "COMPLETED":
                    return
                connection.execute("INSERT INTO execution_tasks(execution_id,conversation_id,thread_id,task_id,description,dependencies_json,status,assigned_agent,started_at,completed_at,retry_count,error,output_ref,output_json,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(execution_id,task_id) DO UPDATE SET status=excluded.status,assigned_agent=excluded.assigned_agent,started_at=COALESCE(execution_tasks.started_at,excluded.started_at),completed_at=excluded.completed_at,retry_count=excluded.retry_count,error=excluded.error,output_ref=excluded.output_ref,output_json=excluded.output_json,updated_at=excluded.updated_at", (execution_id, conversation_id, thread_id, task_id, description, json.dumps(dependencies, ensure_ascii=False), status, assigned_agent, started_at, completed_at, max(0, int(retry_count)), safe_error, f"execution:{execution_id}:task:{task_id}:output", output_json, self._now()))
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not persist specialist task ({type(exc).__name__}).") from None

    def record_observability_event(self, category: str, event: str, *, execution_id: str | None = None, task_id: str | None = None, status: str | None = None, duration_ms: int | None = None, retry_count: int | None = None, error_category: str | None = None, details: dict | None = None) -> dict:
        """Append a redacted structured event to a tamper-evident hash chain."""
        import re

        def safe_label(value, max_len=80):
            if value is None:
                return None
            text = str(redact_secrets(str(value)))
            text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", text).strip("_")
            return text[:max_len]

        category = safe_label(category) or "unknown"
        event = safe_label(event) or "unknown"
        status = safe_label(status, 40)
        error_category = safe_label(error_category, 60)
        execution_id = safe_label(execution_id, 128)
        task_id = safe_label(task_id, 128)
        details_value = redact_secrets(details or {})
        details_json = json.dumps(details_value, ensure_ascii=False, sort_keys=True, default=str)
        if contains_sensitive_data(details_json):
            details_json = json.dumps({"redacted": "sensitive details omitted"}, ensure_ascii=False, sort_keys=True)
        details_json = details_json[:8000]
        duration = max(0, min(int(duration_ms), 86_400_000)) if duration_ms is not None else None
        retries = max(0, min(int(retry_count), 1000)) if retry_count is not None else None
        timestamp = self._now()
        event_id = str(uuid.uuid4())
        payload = {"event_id": event_id, "timestamp": timestamp, "execution_id": execution_id, "task_id": task_id, "category": category, "event": event, "status": status, "duration_ms": duration, "retry_count": retries, "error_category": error_category, "details_json": details_json}
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                previous = connection.execute("SELECT event_hash FROM observability_events ORDER BY seq DESC LIMIT 1").fetchone()
                previous_hash = previous[0] if previous else ""
                digest = hashlib.sha256((previous_hash + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()
                connection.execute("INSERT INTO observability_events(event_id,timestamp,execution_id,task_id,category,event,status,duration_ms,retry_count,error_category,details_json,previous_hash,event_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (event_id, timestamp, execution_id, task_id, category, event, status, duration, retries, error_category, details_json, previous_hash, digest))
            return {**payload, "previous_hash": previous_hash, "event_hash": digest}
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not persist monitoring event ({type(exc).__name__}).") from None

    def observability_events(self, limit: int = 100, *, category: str | None = None, execution_id: str | None = None, errors_only: bool = False) -> list[dict]:
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Monitoring event limit must be from 1 to 1000.")
        clauses, params = [], []
        if category:
            clauses.append("category=?")
            params.append(category)
        if execution_id:
            clauses.append("execution_id=?")
            params.append(execution_id)
        if errors_only:
            clauses.append("(status IN ('FAILED','BLOCKED','CANCELLED','TIMEOUT') OR error_category IS NOT NULL OR category IN ('error','security'))")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT event_id,timestamp,execution_id,task_id,category,event,status,duration_ms,retry_count,error_category,details_json,previous_hash,event_hash FROM observability_events" + where + " ORDER BY seq DESC LIMIT ?", (*params, limit)).fetchall()
            result = []
            for row in rows:
                try:
                    details = json.loads(row[10])
                except (ValueError, TypeError):
                    details = {"warning": "Persisted event details are malformed."}
                result.append({"event_id": row[0], "timestamp": row[1], "execution_id": row[2], "task_id": row[3], "category": row[4], "event": row[5], "status": row[6], "duration_ms": row[7], "retry_count": row[8], "error_category": row[9], "details": details, "previous_hash": row[11], "event_hash": row[12]})
            return result
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read monitoring events ({type(exc).__name__}).") from None

    def verify_observability_chain(self) -> dict[str, Any]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT event_id,timestamp,execution_id,task_id,category,event,status,duration_ms,retry_count,error_category,details_json,previous_hash,event_hash FROM observability_events ORDER BY seq").fetchall()
            previous_hash = ""
            for row in rows:
                payload = {"event_id": row[0], "timestamp": row[1], "execution_id": row[2], "task_id": row[3], "category": row[4], "event": row[5], "status": row[6], "duration_ms": row[7], "retry_count": row[8], "error_category": row[9], "details_json": row[10]}
                actual = hashlib.sha256((previous_hash + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()
                if row[11] != previous_hash or row[12] != actual:
                    return {"valid": False, "checked_events": len(rows), "error": "Monitoring event hash chain mismatch."}
                previous_hash = row[12]
            return {"valid": True, "checked_events": len(rows), "error": ""}
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not verify monitoring log ({type(exc).__name__}).") from None

    def monitoring_snapshot(self) -> dict:
        try:
            with self._connect() as connection:
                runs = connection.execute("SELECT status,started_at,updated_at FROM task_runs").fetchall()
                tasks = connection.execute("SELECT task_id,assigned_agent,status,retry_count,started_at,completed_at FROM execution_tasks").fetchall()
                events = connection.execute("SELECT event,category,status,duration_ms,retry_count,error_category,details_json FROM observability_events").fetchall()
            durations = []
            for status, started, completed in runs:
                if status in {"COMPLETED", "FAILED", "BLOCKED", "CANCELLED"}:
                    try:
                        durations.append(max(0.0, (datetime.fromisoformat(completed) - datetime.fromisoformat(started)).total_seconds()))
                    except (ValueError, TypeError):
                        pass
            agent_stats = {}
            task_statuses = {"COMPLETED": 0, "FAILED": 0, "BLOCKED": 0, "CANCELLED": 0, "PENDING": 0, "RUNNING": 0, "PAUSED": 0}
            for task_id, assigned_agent, status, retries, started, completed in tasks:
                task_statuses[status] = task_statuses.get(status, 0) + 1
                if task_id.startswith("agent_") and assigned_agent in {"research", "coding_assistant", "analysis", "review"}:
                    item = agent_stats.setdefault(assigned_agent, {"total": 0, "completed": 0, "failed": 0, "retry_count": 0, "duration_seconds": []})
                    item["total"] += 1
                    item["completed"] += status == "COMPLETED"
                    item["failed"] += status in {"FAILED", "BLOCKED", "CANCELLED"}
                    item["retry_count"] += retries or 0
                    if started and completed:
                        try:
                            item["duration_seconds"].append(max(0.0, (datetime.fromisoformat(completed) - datetime.fromisoformat(started)).total_seconds()))
                        except (ValueError, TypeError):
                            pass
            tool_counts = {}
            retry_total = 0
            timeout_count = 0
            retry_total += sum(retries or 0 for _task_id, _agent, _status, retries, _started, _completed in tasks)
            for event, category, status, _duration, retries, error_category, details_json in events:
                if category == "model":
                    retry_total += retries or 0
                timeout_count += error_category == "timeout"
                if event == "tool_execution":
                    try:
                        tool = json.loads(details_json).get("tool", "unknown")
                    except (ValueError, TypeError, AttributeError):
                        tool = "unknown"
                    tool_counts[tool] = tool_counts.get(tool, 0) + 1
            return {"executions": {"total": len(runs), "successful": sum(row[0] == "COMPLETED" for row in runs), "failed": sum(row[0] in {"FAILED", "BLOCKED"} for row in runs), "cancelled": sum(row[0] == "CANCELLED" for row in runs), "average_duration_seconds": round(sum(durations) / len(durations), 3) if durations else 0.0}, "tasks": {"total": len(tasks), "by_status": task_statuses, "completion_rate": round(task_statuses["COMPLETED"] / len(tasks), 4) if tasks else 0.0}, "agents": agent_stats, "tools": tool_counts, "retry_count": retry_total, "timeout_count": timeout_count}
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not read monitoring statistics ({type(exc).__name__}).") from None

    @staticmethod
    def _experience_scope(conversation_id: str) -> str:
        if not isinstance(conversation_id, str) or not conversation_id.strip() or len(conversation_id) > 256:
            raise ValueError("A valid conversation ID is required for task experience memory.")
        return hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()

    def add_task_experience(self, conversation_id: str, task_type: str, selected_tool: str, outcome: str, failure_category: str, recovery_strategy: str, verified: bool) -> None:
        """Persist categorical task experience without arguments, prompts, or outputs."""
        allowed_tools = {"calculator", "file_reader", "file_creator", "web_search", "email_drafter", "none"}
        allowed_outcomes = {"COMPLETED", "FAILED", "BLOCKED", "CANCELLED"}
        allowed_categories = {"none", "authorization_or_approval", "transient_or_deadline", "dependency_resolution", "verification_failure", "tool_or_generation_failure"}
        allowed_strategies = {"none", "retry", "replan", "stop"}
        if task_type not in allowed_tools or selected_tool not in allowed_tools or outcome not in allowed_outcomes or failure_category not in allowed_categories or recovery_strategy not in allowed_strategies or type(verified) is not bool:
            raise ValueError("Task experience fields must use supported categorical values.")
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO task_experiences VALUES(?,?,?,?,?,?,?,?,?)",
                    (str(uuid.uuid4()), self._experience_scope(conversation_id), task_type, selected_tool, outcome, failure_category, recovery_strategy, int(verified), self._now()),
                )
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not save task experience ({type(exc).__name__}).") from None

    def relevant_task_experiences(self, conversation_id: str, query: str, limit: int = 5) -> list[dict]:
        """Retrieve only same-conversation experiences matching tool-related query terms."""
        if not isinstance(query, str) or not query.strip() or not isinstance(limit, int) or not 0 <= limit <= 20:
            raise ValueError("A non-empty experience query and a limit from 0 to 20 are required.")
        aliases = {
            "calculator": {"calculator", "calculate", "math", "arithmetic", "number"},
            "file_reader": {"read", "reader", "file", "document", "text"},
            "file_creator": {"create", "creator", "write", "save", "file", "report", "text"},
            "web_search": {"search", "web", "research", "latest", "online"},
            "email_drafter": {"email", "draft", "message"},
            "none": {"answer", "explain", "summarize", "write", "report"},
        }
        words = set(__import__("re").findall(r"[a-z0-9]+", query.casefold()))
        scope = self._experience_scope(conversation_id)
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT task_type, selected_tool, outcome, failure_category, recovery_strategy, verified, created_at FROM task_experiences WHERE conversation_scope=? ORDER BY created_at DESC LIMIT 100", (scope,)).fetchall()
            ranked = []
            for row in rows:
                overlap = len(words & aliases.get(row[0], {row[1]}))
                if overlap:
                    ranked.append((overlap, row[6], row))
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return [{"task_type": row[0], "selected_tool": row[1], "outcome": row[2], "failure_category": row[3], "recovery_strategy": row[4], "verified": bool(row[5]), "created_at": row[6]} for _score, _created, row in ranked[:limit]]
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError(f"Could not retrieve task experience ({type(exc).__name__}).") from None

    @staticmethod
    def _task_row(row: tuple) -> dict:
        return {"id": row[0], "objective": row[1], "thread_id": row[2], "plan": json.loads(row[3]), "records": json.loads(row[4]), "status": row[5], "final_summary": row[6], "started_at": row[7], "updated_at": row[8], "conversation_id": row[9] if len(row) > 9 else "default"}

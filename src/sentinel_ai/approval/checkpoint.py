"""Small durable LangGraph checkpointer backed by a local SQLite file.

Checkpoint payloads are serialized only by LangGraph's configured serializer. The
SQLite database is local application state and should be kept on a trusted disk.
"""

import base64
import json
import sqlite3
import threading
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from sentinel_ai.config import load_settings
from sentinel_ai.runtime.database import backup_database, check_database, restore_database


class SQLiteSaver(InMemorySaver):
    """Persist LangGraph's checkpoint tables between process runs using SQLite."""

    def __init__(self, database: str | Path):
        self.database = str(database)
        self.timeout_seconds = load_settings().database_timeout_seconds
        self._lock = threading.RLock()
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        super().__init__()
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS graph_state (id INTEGER PRIMARY KEY CHECK(id=1), payload BLOB NOT NULL)")
            row = connection.execute("SELECT payload FROM graph_state WHERE id=1").fetchone()
        if row:
            try:
                storage, writes, blobs = self._decode(json.loads(row[0]))
                self.storage = defaultdict(lambda: defaultdict(dict), {thread: defaultdict(dict, namespaces) for thread, namespaces in storage.items()})
                self.writes = defaultdict(dict, writes)
                self.blobs = defaultdict(dict, blobs)
            except Exception as exc:
                raise RuntimeError("LangGraph checkpoint database is invalid; workflow stopped safely.") from exc

    def _persist(self) -> None:
        payload = json.dumps(self._encode((self.storage, self.writes, self.blobs)), separators=(",", ":")).encode("utf-8")
        with self._connect() as connection:
            connection.execute("INSERT INTO graph_state(id, payload) VALUES(1, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload", (payload,))

    def _reload(self) -> None:
        with self._connect() as connection:
            row = connection.execute("SELECT payload FROM graph_state WHERE id=1").fetchone()
        if row:
            storage, writes, blobs = self._decode(json.loads(row[0]))
            self.storage = defaultdict(lambda: defaultdict(dict), {thread: defaultdict(dict, namespaces) for thread, namespaces in storage.items()})
            self.writes = defaultdict(dict, writes)
            self.blobs = defaultdict(dict, blobs)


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

    @classmethod
    def _encode(cls, value):
        if isinstance(value, bytes):
            return {"__type__": "bytes", "data": base64.b64encode(value).decode("ascii")}
        if isinstance(value, tuple):
            return {"__type__": "tuple", "items": [cls._encode(item) for item in value]}
        if isinstance(value, dict):
            return {"__type__": "dict", "items": [[cls._encode(key), cls._encode(item)] for key, item in value.items()]}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported checkpoint value type: {type(value).__name__}")

    @classmethod
    def _decode(cls, value):
        if not isinstance(value, dict) or "__type__" not in value:
            return value
        if value["__type__"] == "bytes":
            return base64.b64decode(value["data"], validate=True)
        if value["__type__"] == "tuple":
            return tuple(cls._decode(item) for item in value["items"])
        if value["__type__"] == "dict":
            return {cls._decode(key): cls._decode(item) for key, item in value["items"]}
        raise ValueError("Unknown checkpoint serialization type.")

    def put(self, *args: Any, **kwargs: Any):
        with self._lock:
            result = super().put(*args, **kwargs)
            self._persist()
            return result

    def put_writes(self, *args: Any, **kwargs: Any):
        with self._lock:
            result = super().put_writes(*args, **kwargs)
            self._persist()
            return result

    def check_integrity(self) -> dict:
        return check_database(self.database, {"graph_state"})

    def backup_to(self, destination: str | Path) -> Path:
        return backup_database(self.database, destination)

    def restore_from(self, backup: str | Path, *, confirm_overwrite: bool = False) -> Path:
        with self._lock:
            restored = restore_database(backup, self.database, confirm_overwrite=confirm_overwrite, required_tables={"graph_state"})
            self._reload()
            return restored

import os
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from sentinel_ai.config import ConfigurationError, load_settings
from sentinel_ai.execution.task_executor import TaskExecutor
from sentinel_ai.memory.memory_store import MemoryStore, MemoryStoreError
from sentinel_ai.approval.approval_manager import ApprovalManager
from sentinel_ai.runtime.database import DatabaseOperationError, backup_database, check_database, restore_database
from sentinel_ai.runtime.health import check_workspace
from sentinel_ai.runtime.lifecycle import Lifecycle, ShutdownRequested, lifecycle
from sentinel_ai.security.guardrails import GuardrailDecision


class ProductionReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = MemoryStore(self.root / "memory.sqlite3", self.root)

    def test_configuration_defaults_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings(load_env=False)
        self.assertEqual(settings.max_concurrency, 3)
        self.assertEqual(settings.model_attempts, 3)
        self.assertFalse(settings.model_api_key_configured)
        with patch.dict(os.environ, {"GEMINI_MAX_ATTEMPTS": "nope"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "GEMINI_MAX_ATTEMPTS"):
                load_settings(load_env=False)
        with patch.dict(os.environ, {"SENTINEL_AGENT_MAX_CONCURRENCY": "9"}, clear=True):
            with self.assertRaises(ConfigurationError):
                load_settings(load_env=False)

    def test_database_backup_restore_and_no_overwrite_default(self):
        self.store.add_memory("harmless fact", "general_context")
        backup = backup_database(self.store.database, self.root / "backup.sqlite3", workspace=self.root)
        self.assertTrue(check_database(backup, {"memories", "task_runs"})["ok"])
        destination = self.root / "restore.sqlite3"
        restore_database(backup, destination, workspace=self.root, required_tables={"memories", "task_runs"})
        restored = MemoryStore(destination, self.root)
        self.assertEqual(restored.list_memories()[0]["content"], "harmless fact")
        with self.assertRaisesRegex(DatabaseOperationError, "confirmation"):
            restore_database(backup, destination, workspace=self.root)
        with self.assertRaises(DatabaseOperationError):
            backup_database(self.store.database, backup, workspace=self.root)

    def test_restore_requires_explicit_overwrite_confirmation(self):
        backup = backup_database(self.store.database, self.root / "backup.sqlite3", workspace=self.root)
        target = self.root / "live.sqlite3"
        target.write_bytes(b"preserve this file")
        with self.assertRaises(DatabaseOperationError):
            restore_database(backup, target, workspace=self.root)
        self.assertEqual(target.read_bytes(), b"preserve this file")
        restore_database(backup, target, confirm_overwrite=True, workspace=self.root)
        self.assertTrue(check_database(target)["ok"])

    def test_corrupt_database_is_detected_and_memory_store_fails_closed(self):
        corrupt = self.root / "corrupt.sqlite3"
        corrupt.write_bytes(b"not a database")
        self.assertFalse(check_database(corrupt)["ok"])
        with self.assertRaises(MemoryStoreError):
            MemoryStore(corrupt, self.root)

    def test_migration_initialization_failure_is_reported_safely(self):
        with patch("sentinel_ai.memory.memory_store.sqlite3.connect", side_effect=sqlite3.OperationalError("disk unavailable")):
            with self.assertRaisesRegex(MemoryStoreError, "database unavailable or corrupted"):
                MemoryStore(self.root / "migration-failure.sqlite3", self.root)

    def test_database_from_newer_schema_is_rejected(self):
        newer = self.root / "newer.sqlite3"
        with closing(sqlite3.connect(newer)) as connection:
            connection.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            connection.execute("INSERT INTO schema_migrations VALUES (99, 'future')")
            connection.commit()
        with self.assertRaisesRegex(MemoryStoreError, "newer than this Sentinel version"):
            MemoryStore(newer, self.root)

    def test_invalid_or_corrupt_backup_is_never_restored(self):
        corrupt = self.root / "bad-backup.sqlite3"
        corrupt.write_bytes(b"broken")
        target = self.root / "target.sqlite3"
        with self.assertRaises(DatabaseOperationError):
            restore_database(corrupt, target, workspace=self.root)
        self.assertFalse(target.exists())

    def test_workspace_health_detects_and_cleans_old_incomplete_temp_files(self):
        temp = self.root / ".sentinel-incomplete-old.tmp"
        temp.write_text("partial", encoding="utf-8")
        old = time.time() - 90000
        os.utime(temp, (old, old))
        report = check_workspace(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(report["stale_temporary_files_removed"], 1)
        self.assertFalse(temp.exists())

    def test_shutdown_waits_for_active_work_and_rejects_new_work(self):
        manager = Lifecycle()
        entered = threading.Event()
        release = threading.Event()
        def active():
            with manager.execution():
                entered.set()
                release.wait(2)
        worker = threading.Thread(target=active)
        worker.start()
        self.assertTrue(entered.wait(1))
        result = []
        shutdown = threading.Thread(target=lambda: result.append(manager.request_shutdown(timeout=2)))
        shutdown.start()
        time.sleep(0.02)
        with self.assertRaises(ShutdownRequested):
            with manager.execution():
                pass
        release.set()
        worker.join(2)
        shutdown.join(2)
        self.assertEqual(result, [True])

    def test_task_executor_pauses_at_boundary_without_side_effect(self):
        task = {"id": "create", "description": "Create report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "Report"}, "dependencies": [], "critical": True}
        self.store.create_task_run("shutdown-run", "Create report", "thread", [task])
        calls = []
        executor = TaskExecutor(self.store, ApprovalManager(self.root / "approvals.sqlite3"), lambda *args: calls.append(args), lambda tool, args, req: GuardrailDecision(True, tool, "MEDIUM", "ok"), lambda _: "unused", lambda _: "APPROVED")
        lifecycle.request_shutdown(timeout=0)
        self.addCleanup(lifecycle.reset_for_tests)
        result = executor.run("shutdown-run", "thread", "Create report", [task])
        self.assertEqual(result["task_status"], "PAUSED")
        self.assertEqual(calls, [])
        self.assertEqual(self.store.get_task_run("shutdown-run")["status"], "PAUSED")


if __name__ == "__main__":
    unittest.main()


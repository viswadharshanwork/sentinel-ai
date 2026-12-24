import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.monitoring.observability import categorize_error, emit_event, render_command, system_health


class ObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(workspace=self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_structured_event_redacts_secrets_and_hash_chain_verifies(self):
        event = emit_event("tool", "tool_execution", store=self.store, execution_id="exec-1", task_id="task-1", status="COMPLETED", details={"tool": "calculator", "token": "AIzaSyD-0123456789012345678901234567890123"})
        self.assertTrue(event)
        row = self.store.observability_events(1)[0]
        self.assertEqual(row["execution_id"], "exec-1")
        self.assertEqual(row["task_id"], "task-1")
        self.assertNotIn("AIzaSyD-0123456789012345678901234567890123", str(row))
        self.assertTrue(self.store.verify_observability_chain()["valid"])

    def test_metrics_use_persisted_execution_task_and_tool_rows(self):
        self.store.create_task_run("e1", "calculate", "thread1", [], "c1")
        self.store.update_task_run("e1", [], [], "COMPLETED", "done")
        self.store.record_specialist_task("e1", "c1", "thread1", "agent_research", "research", [], "COMPLETED", "research", started_at="2026-01-01T00:00:00+00:00", completed_at="2026-01-01T00:00:02+00:00", retry_count=1)
        emit_event("tool", "tool_execution", store=self.store, status="COMPLETED", details={"tool": "calculator"})
        emit_event("model", "model_failure", store=self.store, status="TIMEOUT", error=TimeoutError("deadline"), retry_count=2)
        stats = self.store.monitoring_snapshot()
        self.assertEqual(stats["executions"]["successful"], 1)
        self.assertEqual(stats["agents"]["research"]["completed"], 1)
        self.assertEqual(stats["tools"]["calculator"], 1)
        self.assertEqual(stats["timeout_count"], 1)
        self.assertEqual(stats["retry_count"], 3)

    def test_error_categories_are_stable(self):
        self.assertEqual(categorize_error(TimeoutError("deadline")), "timeout")
        self.assertEqual(categorize_error(RuntimeError("sqlite database error")), "database")
        self.assertEqual(categorize_error(RuntimeError("HTTP 503 provider")), "provider")

    def test_health_reports_configuration_presence_without_connectivity_claim(self):
        with patch.dict("os.environ", {}, clear=True), patch("sentinel_ai.config.load_dotenv"), patch("sentinel_ai.llm_config._load_project_env"):
            report = system_health(self.store)
        self.assertEqual(report["checks"]["model_configuration"]["status"], "not_configured")
        self.assertEqual(report["checks"]["model_configuration"]["external_connectivity"], "not_checked")
        self.assertEqual(report["checks"]["sqlite"]["status"], "ok")

    def test_health_reports_selected_provider_without_exposing_its_credential(self):
        with patch.dict("os.environ", {"SENTINEL_MODEL_PROVIDER": "openai", "OPENAI_MODEL": "test-model", "OPENAI_API_KEY": "mock-secret"}, clear=True), patch("sentinel_ai.llm_config._load_project_env"):
            report = system_health(self.store)
        check = report["checks"]["model_configuration"]
        self.assertEqual(check["provider"], "openai")
        self.assertEqual(check["model"], "test-model")
        self.assertTrue(check["credential_configured"])
        self.assertEqual(check["external_connectivity"], "not_checked")
        self.assertNotIn("mock-secret", str(check))

    def test_monitoring_commands_report_persisted_values(self):
        self.store.create_task_run("e1", "objective", "thread1", [], "c1")
        self.store.update_task_run("e1", [], [], "COMPLETED", "done")
        self.assertIn("1 total, 1 successful", render_command("system statistics", self.store))
        self.assertIn("e1: COMPLETED", render_command("execution history", self.store))
        self.assertIn("event_chain=valid", render_command("system diagnostics", self.store))

    def test_sqlite_failure_is_reported_as_degraded_health(self):
        broken = type("BrokenStore", (), {"_connect": lambda self: (_ for _ in ()).throw(OSError("unavailable")), "workspace": Path(self.temp.name), "list_memories": lambda self: None, "recent_task_runs": lambda self, n: []})()
        report = system_health(broken)
        self.assertEqual(report["checks"]["sqlite"]["status"], "unavailable")
        self.assertEqual(report["overall"], "degraded")


if __name__ == "__main__":
    unittest.main()


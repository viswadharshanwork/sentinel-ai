"""Phase 14 execution persistence, state transitions, and recovery tests."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sentinel_ai import agent
from sentinel_ai.approval.approval_manager import ApprovalError, ApprovalManager
from sentinel_ai.approval.approval_models import ApprovalStatus
from sentinel_ai.collaboration.orchestrator import run_collaboration
from sentinel_ai.execution.task_executor import TaskExecutor
from sentinel_ai.memory.memory_store import MemoryStore, MemoryStoreError
from sentinel_ai.security.guardrails import GuardrailDecision


def calculator_task(task_id="calc", expression="2 + 3", dependencies=None):
    return {"id": task_id, "description": f"Calculate {expression}", "tool": "calculator", "arguments": {"expression": expression}, "dependencies": dependencies or [], "critical": True}


class PersistentExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "memory.sqlite3"
        self.store = MemoryStore(self.database, workspace=self.temp.name)

    def test_schema_migration_adds_task_tables_and_conversation_column(self):
        old_db = Path(self.temp.name) / "legacy.sqlite3"
        connection = sqlite3.connect(old_db)
        try:
            connection.execute("CREATE TABLE task_runs (id TEXT PRIMARY KEY, objective TEXT NOT NULL, thread_id TEXT NOT NULL, plan_json TEXT NOT NULL, records_json TEXT NOT NULL, status TEXT NOT NULL, final_summary TEXT NOT NULL, started_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
            connection.execute("INSERT INTO task_runs VALUES('old','Old task','thread','[]','[]','PENDING','','now','now')")
            connection.commit()
        finally:
            connection.close()
        migrated = MemoryStore(old_db, workspace=self.temp.name)
        self.assertEqual(migrated.get_task_run("old")["conversation_id"], "")
        connection = sqlite3.connect(old_db)
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            cols = {row[1] for row in connection.execute("PRAGMA table_info(task_runs)")}
            self.assertIn("execution_tasks", tables)
            self.assertIn("schema_migrations", tables)
            self.assertIn("conversation_id", cols)
        finally:
            connection.close()

    def test_persists_execution_and_task_metadata_transactionally(self):
        plan = [calculator_task(), calculator_task("second", "6 * 7", ["calc"])]
        self.store.create_task_run("run-a", "Calculate", "thread-a", plan, "conversation-a")
        self.store.update_task_run("run-a", plan, [{"task_id": "calc", "description": "First", "status": "COMPLETED", "result": 5, "started_at": "start", "completed_at": "done", "retry_count": 1}], "RUNNING")
        run = MemoryStore(self.database, workspace=self.temp.name).execution_status("run-a")
        self.assertEqual(run["conversation_id"], "conversation-a")
        first, second = run["tasks"]
        self.assertEqual((first["status"], first["assigned_agent"], first["retry_count"]), ("COMPLETED", "planning", 1))
        self.assertEqual(first["output"], 5)
        self.assertEqual(second["dependencies"], ["calc"])
        self.assertEqual(second["output_ref"], "execution:run-a:task:second:output")
        self.assertEqual(second["status"], "PENDING")

    def test_recovery_preserves_completed_tasks_and_resets_interrupted_work(self):
        plan = [calculator_task(), calculator_task("second", "6 * 7", ["calc"])]
        self.store.create_task_run("run-recover", "Calculate twice", "thread-r", plan, "conv-r")
        self.store.update_task_run("run-recover", plan, [{"task_id": "calc", "status": "COMPLETED", "result": 5, "started_at": "s", "completed_at": "c"}, {"task_id": "second", "status": "RUNNING", "started_at": "s2"}], "RUNNING")
        self.assertEqual(self.store.latest_unfinished_task_run()["id"], "run-recover")
        self.store = MemoryStore(self.database, workspace=self.temp.name)
        recovered = self.store.prepare_execution_recovery("run-recover")
        self.assertEqual([item["status"] for item in recovered["records"]], ["COMPLETED", "PENDING"])
        self.assertEqual([item["status"] for item in self.store.execution_task_history("run-recover")], ["COMPLETED", "PENDING"])

    def test_executor_does_not_repeat_completed_task_and_revalidates_pending_task(self):
        plan = [calculator_task(), calculator_task("second", "6 * 7", ["calc"])]
        self.store.create_task_run("run-exec-recover", "Calculate twice", "thread-r", plan)
        self.store.update_task_run("run-exec-recover", plan, [{"task_id": "calc", "description": plan[0]["description"], "tool": "calculator", "arguments": plan[0]["arguments"], "status": "COMPLETED", "result": 5}, {"task_id": "second", "description": plan[1]["description"], "tool": "calculator", "arguments": plan[1]["arguments"], "status": "RUNNING"}], "RUNNING")
        calls = []
        approval = ApprovalManager(Path(self.temp.name) / "approvals.sqlite3")
        executor = TaskExecutor(self.store, approval, lambda tool, args, request, aid: (calls.append(args["expression"]) or GuardrailDecision(True, tool, "LOW", "ok"), 42), lambda tool, args, objective: GuardrailDecision(True, tool, "LOW", "ok"), lambda _prompt: "ok", lambda _request: self.fail("No approval expected"))
        result = executor.run("run-exec-recover", "thread-r", "Calculate twice", plan, recovery=True)
        self.assertEqual(calls, ["6 * 7"])
        self.assertEqual(result["task_status"], "COMPLETED")
        self.assertEqual([record["status"] for record in result["task_records"]], ["COMPLETED", "COMPLETED"])

    def test_pause_resume_cancel_and_invalid_state_transitions(self):
        plan = [calculator_task()]
        self.store.create_task_run("run-controls", "Control task", "thread-c", plan)
        self.assertTrue(self.store.pause_execution("run-controls"))
        self.assertEqual(self.store.get_task_run("run-controls")["status"], "PAUSED")
        self.assertTrue(self.store.resume_execution("run-controls"))
        self.assertEqual(self.store.get_task_run("run-controls")["status"], "RUNNING")
        self.assertTrue(self.store.cancel_execution("run-controls"))
        self.assertEqual(self.store.get_task_run("run-controls")["status"], "CANCELLED")
        self.assertFalse(self.store.resume_execution("run-controls"))
        with self.assertRaises(ValueError):
            self.store.update_task_run("run-controls", plan, [], "COMPLETED")

    def test_pause_stops_at_task_boundary_and_resume_skips_completed_work(self):
        plan = [calculator_task(), calculator_task("second", "6 * 7", ["calc"])]
        self.store.create_task_run("run-pause", "Calculate twice", "thread-pause", plan)
        approval = ApprovalManager(Path(self.temp.name) / "pause-approvals.sqlite3")
        calls = []
        def tool_runner(tool, args, request, approval_id):
            calls.append(args["expression"])
            if len(calls) == 1:
                self.assertTrue(self.store.pause_execution("run-pause"))
                self.assertEqual(self.store.get_task_run("run-pause")["status"], "PAUSED")
            return GuardrailDecision(True, tool, "LOW", "ok"), len(calls)
        executor = TaskExecutor(self.store, approval, tool_runner, lambda tool, args, objective: GuardrailDecision(True, tool, "LOW", "ok"), lambda _prompt: "ok", lambda _request: self.fail("No approval expected"))
        paused = executor.run("run-pause", "thread-pause", "Calculate twice", plan)
        self.assertEqual(paused["task_status"], "PAUSED")
        self.assertEqual(calls, ["2 + 3"])
        self.assertEqual(paused["task_records"][0]["status"], "COMPLETED")
        self.assertTrue(self.store.resume_execution("run-pause"))
        completed = executor.run("run-pause", "thread-pause", "Calculate twice", plan, recovery=True)
        self.assertEqual(completed["task_status"], "COMPLETED")
        self.assertEqual(calls, ["2 + 3", "6 * 7"])

    def test_database_transaction_failure_does_not_partially_update_run(self):
        plan = [calculator_task()]
        self.store.create_task_run("run-tx", "Transaction", "thread-tx", plan)
        with self.assertRaises(ValueError):
            self.store.update_task_run("run-tx", [{}], [], "RUNNING")
        self.assertEqual(self.store.get_task_run("run-tx")["status"], "PENDING")
        self.assertEqual(self.store.execution_task_history("run-tx")[0]["task_id"], "calc")
        with patch.object(self.store, "_connect", side_effect=sqlite3.OperationalError("disk failure")):
            with self.assertRaises(MemoryStoreError):
                self.store.update_task_run("run-tx", plan, [], "RUNNING")
        self.assertEqual(self.store.get_task_run("run-tx")["status"], "PENDING")

    def test_resume_command_restores_persisted_plan_through_graph_recovery_route(self):
        plan = [calculator_task()]
        self.store.create_task_run("run-route", "Calculate 2+3", "thread-original", plan, "conv-route")
        graph = SimpleNamespace(invoke=lambda state, config: {"response": "Recovered", "received_state": state})
        manager = SimpleNamespace(store=self.store)
        with patch.object(agent, "get_memory_manager", return_value=manager), patch.object(agent, "agent_graph", graph):
            result = agent.resume_task_execution("run-route", "conv-route")
        self.assertEqual(result["response"], "Recovered")
        self.assertTrue(result["received_state"]["recovery_mode"])
        self.assertEqual(result["received_state"]["task_plan"], plan)
        self.assertEqual(result["received_state"]["task_thread_id"], "thread-original")

    def test_execution_management_commands_are_recognized(self):
        self.assertEqual(agent._memory_command("pause execution run-1"), ("pause_execution", "run-1"))
        self.assertEqual(agent._memory_command("resume execution run-1"), ("resume_execution", "run-1"))
        self.assertEqual(agent._memory_command("cancel execution run-1"), ("cancel_execution", "run-1"))
        self.assertEqual(agent._memory_command("execution status run-1"), ("execution_status", "run-1"))
        self.assertEqual(agent._memory_command("execution tasks run-1"), ("execution_tasks", "run-1"))
        self.assertEqual(agent._memory_command("list previous executions"), ("list_executions", ""))

    def test_stale_approval_is_invalidated_and_consumed_approval_is_never_replayed(self):
        manager = ApprovalManager(Path(self.temp.name) / "approvals2.sqlite3")
        pending = manager.create("file_creator", {"filename": "report.txt", "content": "safe"}, "MEDIUM")
        manager.decide(pending.approval_id, "APPROVED", "file_creator", pending.arguments)
        self.assertTrue(manager.invalidate_for_recovery(pending.approval_id))
        self.assertEqual(manager.get(pending.approval_id).status, ApprovalStatus.FAILED)
        with self.assertRaises(ApprovalError):
            manager.consume(pending.approval_id, "file_creator", pending.arguments)
        consumed = manager.create("file_creator", {"filename": "other.txt", "content": "safe"}, "MEDIUM")
        manager.decide(consumed.approval_id, "APPROVED", "file_creator", consumed.arguments)
        manager.consume(consumed.approval_id, "file_creator", consumed.arguments)
        self.assertFalse(manager.invalidate_for_recovery(consumed.approval_id))
        with self.assertRaises(ApprovalError):
            manager.consume(consumed.approval_id, "file_creator", consumed.arguments)

    def test_recovery_requires_fresh_approval_for_unconsumed_protected_action(self):
        task = {"id": "create", "description": "Create a report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "A report"}, "dependencies": [], "critical": True}
        manager = ApprovalManager(Path(self.temp.name) / "fresh-approvals.sqlite3")
        old = manager.create("file_creator", task["arguments"], "MEDIUM")
        manager.decide(old.approval_id, "APPROVED", "file_creator", task["arguments"])
        self.store.create_task_run("run-fresh-approval", "Create a report", "thread-new", [task])
        self.store.update_task_run("run-fresh-approval", [task], [{"task_id": "create", "description": task["description"], "tool": task["tool"], "arguments": task["arguments"], "status": "RUNNING", "approval_request": old.to_dict()}], "RUNNING")
        calls = []
        executor = TaskExecutor(self.store, manager, lambda tool, args, request, approval_id: (calls.append(approval_id) or GuardrailDecision(True, tool, "MEDIUM", "ok"), "report.txt"), lambda tool, args, objective: GuardrailDecision(True, tool, "MEDIUM", "ok"), lambda _prompt: "ok", lambda _request: "APPROVED", verifier=lambda *_args: (True, "verified"))
        result = executor.run("run-fresh-approval", "thread-new", "Create a report", [task], recovery=True)
        self.assertEqual(result["task_status"], "COMPLETED")
        self.assertEqual(manager.get(old.approval_id).status, ApprovalStatus.FAILED)
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(calls[0], old.approval_id)

    def test_recovery_never_replays_consumed_approval(self):
        task = {"id": "create", "description": "Create a report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "A report"}, "dependencies": [], "critical": True}
        manager = ApprovalManager(Path(self.temp.name) / "consumed-approvals.sqlite3")
        used = manager.create("file_creator", task["arguments"], "MEDIUM")
        manager.decide(used.approval_id, "APPROVED", "file_creator", task["arguments"])
        manager.consume(used.approval_id, "file_creator", task["arguments"])
        self.store.create_task_run("run-consumed-recovery", "Create a report", "thread-used", [task])
        self.store.update_task_run("run-consumed-recovery", [task], [{"task_id": "create", "description": task["description"], "tool": task["tool"], "arguments": task["arguments"], "status": "RUNNING", "approval_request": used.to_dict()}], "RUNNING")
        calls = []
        executor = TaskExecutor(self.store, manager, lambda *args: calls.append(args), lambda tool, args, objective: GuardrailDecision(True, tool, "MEDIUM", "ok"), lambda _prompt: "ok", lambda _request: "APPROVED", verifier=lambda *_args: (False, "file not present"))
        result = executor.run("run-consumed-recovery", "thread-used", "Create a report", [task], recovery=True)
        self.assertEqual(result["task_status"], "BLOCKED")
        self.assertEqual(calls, [])
        self.assertEqual(manager.get(used.approval_id).status, ApprovalStatus.EXECUTED)

    def test_parallel_specialist_recovery_skips_completed_agent_and_resumes_pending(self):
        self.store.create_task_run("run-agents", "Research current frameworks and review my Python project architecture", "thread-agents", [], "conv-agents")
        self.store.update_task_run("run-agents", [], [], "RUNNING", "")
        self.store.update_task_run("run-agents", [], [], "COMPLETED", "Tools completed")
        self.assertTrue(self.store.begin_specialist_phase("run-agents"))
        self.store.record_specialist_task("run-agents", "conv-agents", "thread-agents", "agent_research", "Research", [], "COMPLETED", "research", output="Saved research output.")
        self.store.record_specialist_task("run-agents", "conv-agents", "thread-agents", "agent_coding_assistant", "Code review", [], "RUNNING", "coding_assistant")
        self.store.prepare_execution_recovery("run-agents")
        calls = []
        result = run_collaboration("Research current frameworks and review my Python project architecture", [], lambda prompt: calls.append(prompt) or "Resumed specialist output.", store=self.store, execution_id="run-agents", conversation_id="conv-agents", thread_id="thread-agents")
        self.assertEqual(result["statuses"]["research"], "COMPLETED")
        self.assertIn("Saved research output", result["output"])
        self.assertFalse(any(prompt.lower().startswith("you are sentinel's research agent") for prompt in calls))
        self.assertTrue(any(prompt.lower().startswith("you are sentinel's coding assistant") for prompt in calls))

    def test_corrupt_execution_json_fails_closed(self):
        plan = [calculator_task()]
        self.store.create_task_run("run-corrupt", "Corrupt", "thread-x", plan)
        connection = sqlite3.connect(self.database)
        try:
            connection.execute("UPDATE task_runs SET records_json='not-json' WHERE id='run-corrupt'")
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(MemoryStoreError):
            self.store.prepare_execution_recovery("run-corrupt")


if __name__ == "__main__":
    unittest.main()

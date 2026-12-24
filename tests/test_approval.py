"""Approval policy, replay, and LangGraph pause/resume regression tests."""

import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.types import Command

from sentinel_ai import agent
from sentinel_ai.approval.approval_manager import ApprovalError, ApprovalManager
from sentinel_ai.approval.approval_models import ApprovalStatus
from sentinel_ai.approval.approval_policy import requires_approval
from sentinel_ai.approval.checkpoint import SQLiteSaver
from sentinel_ai.tools import file_creator


class ApprovalPolicyTests(unittest.TestCase):
    def test_tools_without_approval(self):
        for tool in ("calculator", "file_reader", "web_search", "email_drafter"):
            with self.subTest(tool=tool):
                self.assertFalse(requires_approval(tool))

    def test_file_creator_and_unknown_tools_require_approval(self):
        self.assertTrue(requires_approval("file_creator"))
        self.assertTrue(requires_approval("new_tool"))


class ApprovalManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.manager = ApprovalManager(Path(self.temp.name) / "approvals.sqlite3", ttl_seconds=60)
        self.args = {"filename": "hello.txt", "content": "Hello"}
        self.request = self.manager.create("file_creator", self.args, "MEDIUM")

    def test_approved_request_executes_once_and_is_bound_to_exact_arguments(self):
        self.manager.decide(self.request.approval_id, "APPROVED", "file_creator", self.args)
        consumed = self.manager.consume(self.request.approval_id, "file_creator", self.args)
        self.assertEqual(consumed.status, ApprovalStatus.EXECUTED)
        with self.assertRaises(ApprovalError):
            self.manager.consume(self.request.approval_id, "file_creator", self.args)

    def test_rejection_cannot_be_consumed(self):
        self.manager.decide(self.request.approval_id, "REJECTED", "file_creator", self.args)
        with self.assertRaises(ApprovalError):
            self.manager.consume(self.request.approval_id, "file_creator", self.args)

    def test_invalid_id_decision_and_modified_arguments_fail_closed(self):
        with self.assertRaises(ApprovalError):
            self.manager.decide("missing", "APPROVED", "file_creator", self.args)
        with self.assertRaises(ApprovalError):
            self.manager.decide(self.request.approval_id, "MAYBE", "file_creator", self.args)
        with self.assertRaises(ApprovalError):
            self.manager.decide(self.request.approval_id, "APPROVED", "file_creator", {**self.args, "content": "changed"})

    def test_expired_approval_cannot_execute(self):
        expired = ApprovalManager(Path(self.temp.name) / "expired.sqlite3", ttl_seconds=0)
        request = expired.create("file_creator", self.args, "MEDIUM")
        with self.assertRaises(ApprovalError):
            expired.decide(request.approval_id, "APPROVED", "file_creator", self.args)

    def test_invalid_or_missing_decision_fails_closed(self):
        for decision in (None, "", "yes", "APPROVE "):
            with self.subTest(decision=decision), self.assertRaises(ApprovalError):
                self.manager.decide(self.request.approval_id, decision, "file_creator", self.args)


class ApprovalWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name) / "workspace"
        self.approvals_path = Path(self.temp.name) / "approvals.sqlite3"
        self.checkpoint_path = Path(self.temp.name) / "graph.sqlite3"
        self.manager = ApprovalManager(self.approvals_path)
        self.patch_manager = patch.object(agent, "approval_manager", self.manager)
        self.patch_manager.start()
        self.addCleanup(self.patch_manager.stop)
        from sentinel_ai.memory.memory_manager import MemoryManager
        from sentinel_ai.memory.memory_store import MemoryStore
        self.memory_manager = MemoryManager(MemoryStore(Path(self.temp.name) / "memory.sqlite3", workspace=self.temp.name))
        self.memory_patch = patch.object(agent, "get_memory_manager", return_value=self.memory_manager)
        self.memory_patch.start()
        self.addCleanup(self.memory_patch.stop)
        self.responses = iter(("The user asks for a file.", '{"tool":"file_creator","arguments":{"filename":"hello.txt","content":"Hello"}}'))
        self.gemini = patch.object(agent, "invoke_gemini", lambda _prompt: SimpleNamespace(content=next(self.responses, "The requested file was created.")))
        self.gemini.start()
        self.addCleanup(self.gemini.stop)
        self.create = patch.object(agent, "create_text_file", side_effect=lambda name, content: file_creator.create_text_file(name, content, self.workspace))
        self.create_spy = self.create.start()
        self.addCleanup(self.create.stop)

    def _graph(self):
        return agent.create_agent_graph(SQLiteSaver(self.checkpoint_path))

    def _invoke_until_pause(self, graph, thread_id):
        return graph.invoke({"request": "Create hello.txt containing Hello"}, config={"configurable": {"thread_id": thread_id}})

    def test_workflow_pauses_before_file_creation(self):
        result = self._invoke_until_pause(self._graph(), str(uuid.uuid4()))
        self.assertTrue(result.get("__interrupt__"))
        self.assertFalse((self.workspace / "hello.txt").exists())

    def test_approved_request_executes_exactly_once(self):
        graph, thread = self._graph(), str(uuid.uuid4())
        self._invoke_until_pause(graph, thread)
        result = graph.invoke(Command(resume="APPROVED"), config={"configurable": {"thread_id": thread}})
        self.assertTrue((self.workspace / "hello.txt").is_file())
        self.assertEqual((self.workspace / "hello.txt").read_text(encoding="utf-8"), "Hello")
        self.assertTrue(result["tool_result"]["success"])
        self.assertEqual(self.create_spy.call_count, 1)

    def test_rejected_request_never_executes(self):
        graph, thread = self._graph(), str(uuid.uuid4())
        self._invoke_until_pause(graph, thread)
        result = graph.invoke(Command(resume="REJECTED"), config={"configurable": {"thread_id": thread}})
        self.assertFalse((self.workspace / "hello.txt").exists())
        self.assertTrue(result["tool_result"]["blocked"])
        self.assertIn("not executed", result["response"])

    def test_approval_and_graph_state_survive_recreated_graph(self):
        thread = str(uuid.uuid4())
        paused = self._invoke_until_pause(self._graph(), thread)
        self.assertTrue(paused.get("__interrupt__"))
        new_graph = self._graph()
        checkpoint = new_graph.get_state({"configurable": {"thread_id": thread}})
        self.assertTrue(checkpoint.next)
        resumed = new_graph.invoke(Command(resume="APPROVED"), config={"configurable": {"thread_id": thread}})
        self.assertTrue((self.workspace / "hello.txt").is_file())
        self.assertTrue(resumed["tool_result"]["success"])

    def test_guardrail_block_cannot_be_overridden_by_approval(self):
        with patch.object(agent, "evaluate_tool_request", return_value=agent.GuardrailDecision(False, "file_creator", "HIGH", "Blocked")):
            result = self._graph().invoke({"request": "Create hello.txt", "selected_tool": "file_creator", "tool_arguments": {"filename": "hello.txt", "content": "Hello"}, "needs_tool": True}, config={"configurable": {"thread_id": str(uuid.uuid4())}})
        self.assertFalse((self.workspace / "hello.txt").exists())
        self.assertEqual(result["tool_result"]["error"], "Blocked")

    def test_direct_tool_dispatch_without_approval_is_blocked(self):
        decision, _data = agent._run_tool("file_creator", {"filename": "hello.txt", "content": "Hello"})
        self.assertFalse(decision.allowed)
        self.assertFalse((self.workspace / "hello.txt").exists())


if __name__ == "__main__":
    unittest.main()

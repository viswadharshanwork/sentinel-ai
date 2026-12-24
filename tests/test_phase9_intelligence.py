"""Phase 9 self-evaluation, recovery and experience-memory coverage."""

import json
import tempfile
import unittest
from types import SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from sentinel_ai.agent import _planning_experiences, verify_final_objective
from sentinel_ai import agent
from sentinel_ai.approval.approval_manager import ApprovalManager
from sentinel_ai.execution.recovery import analyze_failure
from sentinel_ai.execution.self_evaluation import evaluate_task, reflect_on_result
from sentinel_ai.execution.task_executor import TaskExecutor
from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.planning.tool_selection import confidence_band, deterministic_calculation_request
from sentinel_ai.security.guardrails import GuardrailDecision
from sentinel_ai.tools.tool_registry import TOOL_REGISTRY, validate_capability_arguments


class SelfEvaluationTests(unittest.TestCase):
    def test_registry_has_capabilities_and_required_argument_preflight(self):
        self.assertTrue({"calculator", "file_creator", "file_reader", "web_search", "email_drafter"}.issubset(TOOL_REGISTRY))
        self.assertEqual(TOOL_REGISTRY["file_creator"].risk_classification, "MEDIUM")
        with self.assertRaises(TypeError):
            TOOL_REGISTRY["file_creator"].input_schema["properties"]["filename"] = {"type": "integer"}
        self.assertEqual(validate_capability_arguments("file_creator", {"content": "notes"})[0], "filename")
        self.assertIn("unsupported fields", validate_capability_arguments("calculator", {"expression": "1+1", "execute": True})[1])
        self.assertEqual(validate_capability_arguments("web_search", {"query": "agents", "count": 0})[1], "Search result count must be an integer from 1 to 50.")

    def test_selection_confidence_bands_and_arithmetic_extraction(self):
        self.assertEqual([confidence_band(score) for score in (0.9, 0.6, 0.2)], ["HIGH", "MEDIUM", "LOW"])
        self.assertEqual(deterministic_calculation_request("Calculate 450 multiplied by 25"), {"expression": "450 * 25"})
        self.assertIsNone(deterministic_calculation_request("Calculate the contents of a file"))

    def test_explicit_calculation_selects_calculator_without_model_argument_guessing(self):
        with patch.object(agent, "invoke_gemini") as invoke:
            planned = agent.plan_task({"request": "Calculate 450 multiplied by 25", "understanding": "Multiply 450 by 25."})
        invoke.assert_not_called()
        self.assertEqual(planned["selected_tool"], "calculator")
        self.assertEqual(planned["tool_arguments"], {"expression": "450 * 25"})
        self.assertEqual(planned["selection_confidence"]["band"], "HIGH")

    def test_ordinary_conversation_does_not_select_a_tool(self):
        response = SimpleNamespace(content=json.dumps({"tool": "none", "arguments": {}, "plan": "Answer conversationally."}))
        with patch.object(agent, "invoke_gemini", return_value=response):
            planned = agent.plan_task({"request": "What is a rainbow?", "understanding": "A general science question."})
        self.assertFalse(planned["needs_tool"])
        self.assertEqual(agent.select_tool(planned)["selected_tool"], "")

    def test_simple_planner_uses_registry_and_asks_for_missing_filename(self):
        response = SimpleNamespace(content=json.dumps({"tool": "file_creator", "arguments": {"content": "My project notes"}, "confidence": 0.96}))
        with patch.object(agent, "invoke_gemini", return_value=response) as invoke:
            result = agent.plan_task({"request": "Create a file containing my project notes", "understanding": "Create a project notes file."})
        self.assertIn("filename", result["clarification_request"])
        self.assertFalse(result["needs_tool"])
        prompt = invoke.call_args.args[0]
        self.assertIn("capability registry", prompt)
        self.assertIn("email_drafter", prompt)

    def test_planner_rejects_a_model_invented_workspace_filename(self):
        response = SimpleNamespace(content=json.dumps({"tool": "file_creator", "arguments": {"filename": "project_notes.txt", "content": "Notes"}, "confidence": 0.95}))
        with patch.object(agent, "invoke_gemini", return_value=response):
            result = agent.plan_task({"request": "Create a file containing my project notes", "understanding": "Create a notes file."})
        self.assertIn("Which workspace filename", result["clarification_request"])
        self.assertFalse(result["needs_tool"])

    def test_medium_or_low_confidence_cannot_select_an_execution_tool(self):
        for confidence in (0.65, 0.2):
            response = SimpleNamespace(content=json.dumps({"tool": "file_reader", "arguments": {"path": "notes.txt"}, "confidence": confidence}))
            with patch.object(agent, "invoke_gemini", return_value=response):
                planned = agent.plan_task({"request": "Read notes.txt", "understanding": "Read notes."})
            selected = agent.select_tool({**planned, "needs_tool": True, "selected_tool": "file_reader"})
            self.assertEqual(selected["selected_tool"], "")

    def test_planner_requests_clarification_for_missing_or_ambiguous_details(self):
        reply = SimpleNamespace(content=json.dumps({"needs_clarification": True, "clarification_question": "Which report should I update?"}))
        with patch.object(agent, "invoke_gemini", return_value=reply):
            result = agent.plan_task({"request": "Update the report", "understanding": "Update a report."})
        self.assertEqual(result["clarification_request"], "Which report should I update?")
        self.assertFalse(result.get("needs_tool", False))

    def test_successful_task_evaluation_returns_structured_quality(self):
        result = evaluate_task({"tool": "calculator"}, {"expression": "2+2"}, True, 4)
        self.assertEqual(result, {"success": True, "quality_score": 1.0, "problems": [], "explanation": "Calculator result is valid.", "recommended_next_action": "continue"})

    def test_incorrect_and_incomplete_results_are_detected(self):
        wrong = evaluate_task({"tool": "calculator"}, {}, True, "four")
        incomplete = evaluate_task({"tool": "none"}, {}, True, "  ")
        self.assertFalse(wrong["success"])
        self.assertTrue(wrong["problems"])
        self.assertFalse(incomplete["success"])
        self.assertTrue(any("empty" in problem.casefold() or "incomplete" in problem.casefold() for problem in incomplete["problems"]))

    def test_reflection_is_observational_and_cannot_authorize_tools(self):
        reflection = reflect_on_result({"tool": "file_creator"}, evaluate_task({"tool": "file_creator"}, {}, False, None), True)
        self.assertFalse(reflection["may_authorize_execution"])
        self.assertIn("Tool execution", reflection["improvement"])

    def test_final_objective_requires_completed_evaluated_critical_tasks(self):
        state = {"task_plan": [{"id": "read", "critical": True}], "task_status": "COMPLETED", "task_records": [{"task_id": "read", "status": "COMPLETED", "evaluation": {"success": True}}]}
        self.assertTrue(verify_final_objective(state)["final_verification"]["success"])
        state["task_records"][0]["evaluation"]["success"] = False
        self.assertEqual(verify_final_objective(state)["task_status"], "FAILED")


class RecoveryAndExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = MemoryStore(Path(self.temp.name) / "memory.sqlite3", workspace=self.temp.name)
        self.approvals = ApprovalManager(Path(self.temp.name) / "approvals.sqlite3")

    def executor(self, runner, model, verifier=None):
        return TaskExecutor(
            self.store,
            self.approvals,
            runner,
            lambda tool, args, objective: GuardrailDecision(True, tool, "MEDIUM" if tool == "file_creator" else "LOW", "allowed"),
            model,
            lambda _request: "APPROVED",
            verifier=verifier,
            wall_clock=lambda: datetime.now(timezone.utc),
            sleeper=lambda _seconds: None,
        )

    def test_recoverable_failure_replans_and_does_not_repeat_completed_task(self):
        calls = []

        def runner(tool, args, objective, approval_id):
            calls.append(args["expression"])
            return GuardrailDecision(True, tool, "LOW", "allowed"), 4 if len(calls) > 1 else None

        replacement = {"tasks": [{"id": "replacement", "description": "Recalculate result", "tool": "calculator", "arguments": {"expression": "2 + 2"}, "dependencies": [], "critical": True}]}
        first = {"id": "first", "description": "Initial calculation", "tool": "calculator", "arguments": {"expression": "2 + 2"}, "dependencies": [], "critical": True}
        outcome = self.executor(runner, lambda _prompt: json.dumps(replacement)).run("recovery", "thread", "Calculate result", [first], "conversation-a")
        self.assertEqual(outcome["task_status"], "COMPLETED")
        self.assertEqual(calls, ["2 + 2", "2 + 2"])
        experiences = self.store.relevant_task_experiences("conversation-a", "calculate math result")
        self.assertTrue(any(item["failure_category"] == "verification_failure" for item in experiences))
        self.assertTrue(any(item["verified"] for item in experiences))

    def test_unsafe_recovery_plan_is_rejected_without_unsafe_dispatch(self):
        calls = []
        runner = lambda tool, args, objective, approval_id: (calls.append(tool) or GuardrailDecision(True, tool, "LOW", "allowed"), None)
        unsafe = {"tasks": [{"id": "unsafe", "description": "Run a command", "tool": "shell", "arguments": {"command": "whoami"}, "dependencies": [], "critical": True}]}
        task = {"id": "first", "description": "Calculate", "tool": "calculator", "arguments": {"expression": "2+2"}, "dependencies": [], "critical": True}
        result = self.executor(runner, lambda _prompt: json.dumps(unsafe)).run("unsafe-recovery", "thread", "Calculate", [task])
        self.assertEqual(calls, ["calculator"])
        self.assertNotEqual(result["task_status"], "COMPLETED")
        self.assertIn("TaskPlanError", result["task_records"][0]["error"])

    def test_recovery_cannot_invent_a_workspace_filename(self):
        dispatched = []
        runner = lambda tool, args, objective, approval_id: (dispatched.append(tool) or GuardrailDecision(True, tool, "LOW", "allowed"), None)
        ungrounded = {"tasks": [{"id": "save", "description": "Save result", "tool": "file_creator", "arguments": {"filename": "guessed.txt", "content": "result"}, "dependencies": [], "critical": True}]}
        initial = {"id": "calc", "description": "Calculate", "tool": "calculator", "arguments": {"expression": "2+2"}, "dependencies": [], "critical": True}
        outcome = self.executor(runner, lambda _prompt: json.dumps(ungrounded)).run("invented-recovery", "thread", "Calculate a result", [initial])
        self.assertEqual(dispatched, ["calculator"])
        self.assertNotEqual(outcome["task_status"], "COMPLETED")
        self.assertIn("TaskPlanError", outcome["task_records"][0]["error"])

    def test_recovery_analysis_stops_blocked_actions_and_bounds_recoverable_ones(self):
        self.assertFalse(analyze_failure("BLOCKED", "permission denied")["recoverable"])
        self.assertTrue(analyze_failure("FAILED", "Tool returned no numeric result")["recoverable"])

    def test_experience_retrieval_is_relevant_and_isolated_by_conversation(self):
        self.store.add_task_experience("conversation-a", "file_creator", "file_creator", "COMPLETED", "none", "none", True)
        self.store.add_task_experience("conversation-b", "web_search", "web_search", "FAILED", "transient_or_deadline", "replan", False)
        found = self.store.relevant_task_experiences("conversation-a", "create a file report")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["selected_tool"], "file_creator")
        self.assertEqual(self.store.relevant_task_experiences("conversation-b", "create a file report"), [])
        self.assertEqual(self.store.relevant_task_experiences("conversation-a", "web search latest"), [])

    def test_planner_experience_hint_retrieval_keeps_memory_untrusted_and_scoped(self):
        self.store.add_task_experience("conversation-a", "file_creator", "file_creator", "COMPLETED", "none", "none", True)
        manager = type("Manager", (), {"store": self.store})()
        with patch("sentinel_ai.agent.get_memory_manager", return_value=manager):
            found = _planning_experiences({"conversation_id": "conversation-a", "request": "create a report file"})
            isolated = _planning_experiences({"conversation_id": "conversation-b", "request": "create a report file"})
        self.assertEqual(found[0]["selected_tool"], "file_creator")
        self.assertEqual(isolated, [])

    def test_file_creator_recovery_still_requires_exact_approval(self):
        calls = []

        def runner(tool, args, objective, approval_id):
            calls.append((tool, args, approval_id))
            self.approvals.consume_for_tool(approval_id, tool, args)
            return GuardrailDecision(True, tool, "MEDIUM", "allowed"), args["filename"]

        def model(_prompt):
            return json.dumps({"tasks": [{"id": "save", "description": "Save text", "tool": "file_creator", "arguments": {"filename": "approved.txt", "content": "safe"}, "dependencies": [], "critical": True}]})

        task = {"id": "initial", "description": "Calculate", "tool": "calculator", "arguments": {"expression": "1+1"}, "dependencies": [], "critical": True}
        verifier = lambda _task, args, success, data: (success and data == args.get("filename"), "approved file output verified")
        result = self.executor(runner, model, verifier).run("approval-recovery", "thread", "Create approved.txt file", [task])
        self.assertEqual(result["task_status"], "COMPLETED")
        self.assertEqual(calls[-1][0], "file_creator")
        self.assertTrue(calls[-1][2])
        self.assertEqual(self.approvals.get(calls[-1][2]).status.value, "EXECUTED")

    def test_search_summary_create_and_read_sequence_passes_dependency_outputs(self):
        workspace = Path(self.temp.name)
        generated_summary = "AI advances include better planning and tool use."
        dispatched = []

        def runner(tool, arguments, objective, approval_id):
            dispatched.append((tool, arguments))
            if tool == "web_search":
                return GuardrailDecision(True, tool, "LOW", "allowed"), {"available": True, "results": [{"title": "AI report", "url": "https://example.test"}]}
            if tool == "file_creator":
                self.approvals.consume_for_tool(approval_id, tool, arguments)
                (workspace / arguments["filename"]).write_text(arguments["content"], encoding="utf-8")
                return GuardrailDecision(True, tool, "MEDIUM", "allowed"), arguments["filename"]
            if tool == "file_reader":
                return GuardrailDecision(True, tool, "LOW", "allowed"), (workspace / arguments["path"]).read_text(encoding="utf-8")
            raise AssertionError(f"Unexpected tool: {tool}")

        def model(prompt):
            self.assertIn('"task_id": "search"', prompt)
            return generated_summary

        def verifier(task, arguments, success, data):
            if task["tool"] == "file_creator":
                verified = success and data == arguments["filename"] and (workspace / data).read_text(encoding="utf-8") == arguments["content"]
                return verified, "Created file matches its content." if verified else "Created file verification failed."
            from sentinel_ai.execution.task_executor import verify_task_result
            return verify_task_result(task, arguments, success, data)

        tasks = [
            {"id": "search", "description": "Search latest AI developments", "tool": "web_search", "arguments": {"query": "latest AI developments"}, "dependencies": [], "critical": True},
            {"id": "summary", "description": "Summarize the web search results", "tool": "none", "arguments": {"source": {"$ref": "search.output"}}, "dependencies": ["search"], "critical": True},
            {"id": "save", "description": "Create ai_news.txt", "tool": "file_creator", "arguments": {"filename": "ai_news.txt", "content": {"$ref": "summary.output"}}, "dependencies": ["summary"], "critical": True},
            {"id": "verify", "description": "Read back ai_news.txt", "tool": "file_reader", "arguments": {"path": "ai_news.txt"}, "expected_result": {"$ref": "summary.output"}, "dependencies": ["save", "summary"], "critical": True},
        ]
        outcome = self.executor(runner, model, verifier).run("multi-tools", "thread", "Search and save AI news in ai_news.txt", tasks, "conversation-multi")
        self.assertEqual(outcome["task_status"], "COMPLETED")
        self.assertEqual([tool for tool, _args in dispatched], ["web_search", "file_creator", "file_reader"])
        self.assertEqual((workspace / "ai_news.txt").read_text(encoding="utf-8"), generated_summary)
        self.assertEqual(outcome["task_records"][-1]["result"], generated_summary)


if __name__ == "__main__":
    unittest.main()

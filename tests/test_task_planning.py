"""Planning and execution recovery tests for Phase 8."""

import json
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from sentinel_ai import agent
from sentinel_ai.approval.approval_manager import ApprovalManager
from sentinel_ai.execution.task_executor import MAX_EXECUTION_SECONDS, MAX_RECOVERY_ATTEMPTS, TaskExecutor, resolve_arguments
from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.planning.task_planner import MAX_TASKS_PER_PLAN, TaskPlanError, parse_task_plan, validate_task_plan
from sentinel_ai.security.guardrails import GuardrailDecision


def calculator_task(task_id="calculate", expression="2 + 2", dependencies=None):
    return {"id": task_id, "description": "Calculate the expression", "tool": "calculator", "arguments": {"expression": expression}, "dependencies": dependencies or [], "critical": True}


class TaskPlanTests(unittest.TestCase):
    def test_simple_task_plan_parses_structured_tool_call(self):
        raw = json.dumps({"objective": "Add values", "tasks": [calculator_task()]})
        plan = parse_task_plan(raw, "Add values")
        self.assertEqual(plan[0]["tool"], "calculator")

    def test_multi_step_plan_and_dependency_order_are_validated(self):
        tasks = [
            {"id": "draft", "description": "Draft report text", "tool": "none", "arguments": {"topic": "agents"}, "dependencies": [], "critical": True},
            {"id": "save", "description": "Save report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": {"$ref": "draft.output"}}, "dependencies": ["draft"], "critical": True},
            {"id": "verify", "description": "Read report", "tool": "file_reader", "arguments": {"path": "report.txt"}, "expected_result": {"$ref": "draft.output"}, "dependencies": ["save", "draft"], "critical": True},
        ]
        result = validate_task_plan("Create and verify a report", tasks)
        self.assertEqual([task["id"] for task in result], ["draft", "save", "verify"])
        with self.assertRaises(TaskPlanError):
            validate_task_plan("Bad order", [tasks[1], tasks[0]])

    def test_plan_rejects_unknown_tools_and_more_than_five_tasks(self):
        with self.assertRaises(TaskPlanError):
            validate_task_plan("Unsafe", [{**calculator_task(), "tool": "shell", "arguments": {"command": "x"}}])
        with self.assertRaises(TaskPlanError):
            validate_task_plan("Too many", [calculator_task(f"task{i}") for i in range(MAX_TASKS_PER_PLAN + 1)])

    def test_result_references_resolve_only_completed_dependency_outputs(self):
        value = resolve_arguments({"content": {"$ref": "draft.output"}}, [{"task_id": "draft", "status": "COMPLETED", "result": "Report text"}])
        self.assertEqual(value, {"content": "Report text"})
        value = resolve_arguments(
            {"content": "$ref:report.output", "summary": "${calc.output}; $ref:report.output"},
            [{"task_id": "calc", "status": "COMPLETED", "result": 4}, {"task_id": "report", "status": "COMPLETED", "result": "Exact report"}],
            ["calc", "report"],
        )
        self.assertEqual(value, {"content": "Exact report", "summary": '4; Exact report'})
        with self.assertRaises(ValueError):
            resolve_arguments({"content": {"$ref": "pending.output"}}, [])
        with self.assertRaises(ValueError):
            resolve_arguments({"content": "$ref:missing.output"}, [], ["declared"])
        with self.assertRaises(ValueError):
            resolve_arguments({"content": "$ref:valid.output and $ref:broken"}, [{"task_id": "valid", "status": "COMPLETED", "result": "x"}], ["valid"])

    def test_planner_accepts_text_references_and_rejects_missing_or_undeclared_references(self):
        valid = [calculator_task("draft"), {"id": "save", "description": "Save generated text", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "$ref:draft.output"}, "dependencies": ["draft"], "critical": True}]
        self.assertEqual(validate_task_plan("Save", valid)[1]["arguments"]["content"], "$ref:draft.output")
        missing = [calculator_task("draft"), {**valid[1], "arguments": {"filename": "report.txt", "content": "$ref:missing.output"}}]
        with self.assertRaises(TaskPlanError):
            validate_task_plan("Save", missing)
        malformed = [calculator_task("draft"), {**valid[1], "arguments": {"filename": "report.txt", "content": "$ref:draft.output $ref:broken"}}]
        with self.assertRaises(TaskPlanError):
            validate_task_plan("Save", malformed)


class TaskExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = MemoryStore(Path(self.temp.name) / "sentinel_memory.sqlite3", workspace=self.temp.name)
        self.approvals = ApprovalManager(Path(self.temp.name) / "approvals.sqlite3")
        self.calls = []

    def executor(self, runner=None, model=None, guardrail=None, approval=None, wall_clock=None, verifier=None):
        def allow(tool, args, request):
            return GuardrailDecision(True, tool, "MEDIUM" if tool == "file_creator" else "LOW", "allowed")

        return TaskExecutor(
            self.store,
            self.approvals,
            runner or (lambda tool, args, request, approval_id: (GuardrailDecision(True, tool, "LOW", "ok"), 4 if tool == "calculator" else {"available": True, "results": [{"title": "Source", "url": "https://example.test"}]})),
            guardrail or allow,
            model or (lambda prompt: "Generated report text"),
            approval or (lambda request: "APPROVED"),
            verifier,
            wall_clock=wall_clock or (lambda: datetime.now(timezone.utc)),
            sleeper=lambda _seconds: None,
        )

    def test_sequential_execution_passes_outputs_to_dependent_tasks(self):
        observed_prompts = []

        def model(prompt):
            observed_prompts.append(prompt)
            return "Downstream used 4"

        tasks = [calculator_task(), {"id": "report", "description": "Summarize the result", "tool": "none", "arguments": {"value": {"$ref": "calculate.output"}}, "dependencies": ["calculate"], "critical": True}]
        outcome = self.executor(model=model).run("run-1", "thread-1", "Calculate and summarize", validate_task_plan("Calculate and summarize", tasks))
        self.assertEqual(outcome["task_status"], "COMPLETED")
        self.assertEqual([record["status"] for record in outcome["task_records"]], ["COMPLETED", "COMPLETED"])
        self.assertIn('"value": 4', observed_prompts[0])

    def test_persists_execution_history_and_completion_timestamps(self):
        tasks = [calculator_task()]
        outcome = self.executor().run("run-history", "thread-history", "Calculate", tasks)
        history = self.store.get_task_run("run-history")
        self.assertEqual(history["status"], "COMPLETED")
        self.assertEqual(history["records"][0]["status"], "COMPLETED")
        self.assertTrue(history["records"][0]["started_at"])
        self.assertTrue(history["records"][0]["completed_at"])
        self.assertEqual(outcome["task_run_id"], "run-history")
        restarted = MemoryStore(Path(self.temp.name) / "sentinel_memory.sqlite3", workspace=self.temp.name)
        self.assertEqual(restarted.get_task_run("run-history")["thread_id"], "thread-history")

    def test_task_history_queries_completed_failed_and_unfinished_runs(self):
        self.store.create_task_run("complete", "Completed objective", "thread-1", [calculator_task()])
        self.store.update_task_run("complete", [calculator_task()], [{"task_id": "calculate", "status": "COMPLETED"}], "COMPLETED", "Done")
        self.store.create_task_run("failed", "Failed objective", "thread-2", [calculator_task()])
        self.store.update_task_run("failed", [calculator_task()], [{"task_id": "calculate", "status": "FAILED"}], "FAILED", "Tool failed")
        self.store.create_task_run("unfinished", "Unfinished objective", "thread-3", [calculator_task()])
        self.store.update_task_run("unfinished", [calculator_task()], [{"task_id": "calculate", "status": "RUNNING"}], "RUNNING")
        self.assertEqual(self.store.recent_task_runs(1)[0]["id"], "unfinished")
        self.assertEqual(self.store.last_failed_task_run()["id"], "failed")
        self.assertEqual(self.store.latest_unfinished_task_run()["thread_id"], "thread-3")

    def test_history_commands_report_recent_and_failed_tasks(self):
        self.store.create_task_run("complete", "Completed objective", "thread-1", [calculator_task()])
        self.store.update_task_run("complete", [calculator_task()], [{"task_id": "calculate", "status": "COMPLETED"}], "COMPLETED", "Done")
        self.store.create_task_run("failed", "Failed objective", "thread-2", [calculator_task()])
        self.store.update_task_run("failed", [calculator_task()], [{"task_id": "calculate", "status": "FAILED"}], "FAILED", "Tool failed")
        manager = __import__("sentinel_ai.memory.memory_manager", fromlist=["MemoryManager"]).MemoryManager(self.store)
        with patch.object(agent, "get_memory_manager", return_value=manager):
            recent = agent.handle_memory_command({"request": "What tasks did you complete recently?"})
            failed = agent.handle_memory_command({"request": "Show me my last failed task."})
        self.assertIn("Completed objective", recent["response"])
        self.assertIn("Failed objective", failed["response"])

    def test_continue_requires_fresh_approval_when_checkpoint_is_missing(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        self.store.create_task_run("unfinished", "Create a file", "thread-waiting", [calculator_task()])
        pending = [{"task_id": "create", "status": "PENDING", "approval_request": {"approval_id": "approval-1"}}]
        self.store.update_task_run("unfinished", [calculator_task()], pending, "RUNNING")
        manager = __import__("sentinel_ai.memory.memory_manager", fromlist=["MemoryManager"]).MemoryManager(self.store)
        graph = Mock()
        graph.get_state.return_value = SimpleNamespace(next=("execute_task_plan",), tasks=())
        with patch.object(agent, "get_memory_manager", return_value=manager), patch.object(agent, "agent_graph", graph), patch.object(agent, "resume_task_execution", return_value={"response": "Fresh approval required."}) as recover:
            response = agent.continue_unfinished_task("continue-test")
        self.assertIn("Fresh approval", response["response"])
        recover.assert_called_once_with("unfinished", "continue-test")
        graph.invoke.assert_not_called()

    def test_tool_failure_is_recorded_and_unfinished_dependencies_are_blocked(self):
        failed = lambda *args: (GuardrailDecision(True, "calculator", "LOW", "ok"), None)
        tasks = [calculator_task(), {"id": "dependent", "description": "Use calculation", "tool": "none", "arguments": {}, "dependencies": ["calculate"], "critical": True}]
        outcome = self.executor(runner=failed, model=lambda _prompt: "{\"tasks\":[]}").run("run-fail", "thread-fail", "Calculate", tasks)
        self.assertNotEqual(outcome["task_status"], "COMPLETED")
        self.assertEqual(outcome["task_records"][0]["status"], "FAILED")
        self.assertEqual(len(outcome["task_records"]), 1, "dependent work must not execute after its prerequisite fails")

    def test_transient_search_failure_retries_only_within_limit(self):
        calls = []

        def fail_search(*args):
            calls.append(args)
            if args[0] == "calculator":
                return GuardrailDecision(True, "calculator", "LOW", "ok"), 4
            return GuardrailDecision(True, "web_search", "LOW", "ok"), {"available": False, "message": "LangSearch search request timed out."}

        replan_response = json.dumps({"tasks": [calculator_task("replacement")]})
        outcome = self.executor(runner=fail_search, model=lambda _prompt: replan_response).run("run-retry", "thread-retry", "Search and calculate", [{"id": "search", "description": "Search the web", "tool": "web_search", "arguments": {"query": "agents"}, "dependencies": [], "critical": True}])
        self.assertEqual(sum(bool(args[1].get("query")) for args in calls), MAX_RECOVERY_ATTEMPTS + 1)
        self.assertEqual(outcome["task_records"][0]["retry_count"], MAX_RECOVERY_ATTEMPTS)

    def test_replanning_preserves_completed_tasks_and_can_recover_failure(self):
        calls = []

        def runner(tool, args, request, approval_id):
            calls.append(args["expression"])
            value = 4 if len(calls) == 2 else None
            return GuardrailDecision(True, tool, "LOW", "ok"), value

        replanned = json.dumps({"tasks": [calculator_task("replacement", "2 + 2")]})
        tasks = [{"id": "first", "description": "Initial check", "tool": "none", "arguments": {}, "dependencies": [], "critical": True}, calculator_task("fails", "1 + 1", ["first"])]
        outcome = self.executor(runner=runner, model=lambda _prompt: "first generated output" if "Complete this task" in _prompt else replanned).run("run-replan", "thread-replan", "Recover calculation", tasks)
        self.assertEqual(outcome["task_status"], "COMPLETED")
        self.assertEqual(outcome["task_records"][0]["task_id"], "first")
        self.assertEqual(outcome["task_records"][0]["status"], "COMPLETED")
        self.assertTrue(any(row["task_id"] == "replacement" and row["status"] == "COMPLETED" for row in outcome["task_records"]))

    def test_replanning_stops_at_three_attempts(self):
        calls = []

        def runner(tool, args, request, approval_id):
            calls.append(args)
            return GuardrailDecision(True, tool, "LOW", "ok"), None

        def replan(_prompt):
            index = sum("replacement" in str(item) for item in calls)
            return json.dumps({"tasks": [calculator_task(f"replacement-{len(calls)}")]})

        result = self.executor(runner=runner, model=replan).run("run-max-replans", "thread-max-replans", "Keep trying", [calculator_task("initial")])
        # One original task plus at most three replacement plans.
        self.assertEqual(len(calls), 4)
        self.assertNotEqual(result["task_status"], "COMPLETED")

    def test_guardrail_block_prevents_dispatch_and_replanning(self):
        runner = Mock()
        blocked = lambda tool, args, request: GuardrailDecision(False, tool, "HIGH", "permission denied")
        outcome = self.executor(runner=runner, guardrail=blocked).run("run-block", "thread-block", "Calculate", [calculator_task()])
        runner.assert_not_called()
        self.assertEqual(outcome["task_status"], "BLOCKED")

    def test_file_creator_requires_exact_human_approval_before_dispatch(self):
        calls = []

        def runner(tool, args, request, approval_id):
            calls.append((tool, args, approval_id))
            self.approvals.consume_for_tool(approval_id, tool, args)
            return GuardrailDecision(True, tool, "MEDIUM", "ok"), args["filename"]

        verifier = lambda task, args, success, data: (success and data == args["filename"], "test verified")
        tasks = [{"id": "create", "description": "Create a report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "Report"}, "dependencies": [], "critical": True}]
        result = self.executor(runner=runner, verifier=verifier).run("run-approve", "thread-approve", "Create report", tasks)
        self.assertEqual(result["task_status"], "COMPLETED")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][2])

    def test_consumed_approval_is_not_replayed_when_file_postcondition_exists(self):
        task = {"id": "create", "description": "Create a report", "tool": "file_creator", "arguments": {"filename": "already-created.txt", "content": "Report"}, "dependencies": [], "critical": True}
        request = self.approvals.create("file_creator", task["arguments"], "MEDIUM")
        self.approvals.decide(request.approval_id, "APPROVED", "file_creator", task["arguments"])
        self.approvals.consume(request.approval_id, "file_creator", task["arguments"])
        (Path(self.temp.name) / "already-created.txt").write_text("Report", encoding="utf-8")
        self.store.create_task_run("run-consumed", "Create report", "thread-consumed", [task])
        pending = [{"task_id": "create", "description": task["description"], "tool": task["tool"], "arguments": task["arguments"], "status": "PENDING", "approval_request": request.to_dict()}]
        self.store.update_task_run("run-consumed", [task], pending, "RUNNING")
        runner = Mock()
        verify = lambda _task, _args, success, data: (success and data == "already-created.txt", "file exists")
        result = self.executor(runner=runner, verifier=verify).run("run-consumed", "thread-consumed", "Create report", [task])
        runner.assert_not_called()
        self.assertEqual(result["task_status"], "COMPLETED")
        self.assertEqual(result["task_records"][0]["verification"], "Recovered executed approval: file exists")

    def test_rejected_approval_cancels_task_without_tool_execution(self):
        runner = Mock()
        tasks = [{"id": "create", "description": "Create a report", "tool": "file_creator", "arguments": {"filename": "report.txt", "content": "Report"}, "dependencies": [], "critical": True}]
        result = self.executor(runner=runner, approval=lambda _request: "REJECTED").run("run-reject", "thread-reject", "Create report", tasks)
        runner.assert_not_called()
        self.assertEqual(result["task_records"][0]["status"], "CANCELLED")
        self.assertEqual(result["task_status"], "CANCELLED")

    def test_verification_failure_is_not_reported_as_success(self):
        tasks = [calculator_task()]
        result = self.executor(verifier=lambda *_args: (False, "wrong result")).run("run-verify", "thread-verify", "Calculate", tasks)
        self.assertNotEqual(result["task_status"], "COMPLETED")
        self.assertTrue(result["task_records"][0]["error"].startswith("wrong result"))

    def test_deadline_expires_before_any_task_is_run(self):
        expired_clock = lambda: datetime.now(timezone.utc) + timedelta(seconds=MAX_EXECUTION_SECONDS + 1)
        runner = Mock()
        result = self.executor(runner=runner, wall_clock=expired_clock).run("run-deadline", "thread-deadline", "Calculate", [calculator_task()])
        runner.assert_not_called()
        self.assertEqual(result["task_records"][0]["status"], "FAILED")
        self.assertIn("deadline", result["task_records"][0]["error"].lower())

    def test_langgraph_pause_and_resume_keep_completed_tasks_and_exact_approval(self):
        memory_manager = __import__("sentinel_ai.memory.memory_manager", fromlist=["MemoryManager"]).MemoryManager(self.store)
        create_calls = []

        def create_file(filename, content):
            create_calls.append((filename, content))
            (Path(self.temp.name) / filename).write_text(str(content), encoding="utf-8")
            return filename

        def read_file(path):
            return (Path(self.temp.name) / path).read_text(encoding="utf-8")

        generated_report = "Sentinel AI report: autonomous agents plan and act safely.\nSecond paragraph remains exact."
        plan = {"objective": "Calculate, write a report, save and verify it", "tasks": [
            calculator_task("calculate"),
            {"id": "format", "description": "Format the numeric result as file text", "tool": "none", "arguments": {"value": {"$ref": "calculate.output"}}, "dependencies": ["calculate"], "critical": True},
            {"id": "save", "description": "Save the report", "tool": "file_creator", "arguments": {"filename": "answer.txt", "content": "$ref:format.output"}, "dependencies": ["format"], "critical": True},
            {"id": "verify", "description": "Read back the saved report", "tool": "file_reader", "arguments": {"path": "answer.txt"}, "expected_result": "$ref:format.output", "dependencies": ["save", "format"], "critical": True},
        ]}
        replies = iter(("The user wants a report file.", json.dumps(plan), generated_report))
        graph = agent.create_agent_graph(InMemorySaver())
        thread = "phase8-task-approval"
        with patch.object(agent, "get_memory_manager", return_value=memory_manager), \
             patch.object(agent, "approval_manager", self.approvals), \
             patch.object(agent, "invoke_gemini", side_effect=lambda _prompt: SimpleNamespace(content=next(replies))), \
             patch.object(agent, "create_text_file", side_effect=create_file) as create_spy, \
             patch.object(agent, "read_text_file", side_effect=read_file) as read_spy, \
             patch.object(agent, "verify_task_result", return_value=(True, "verified")), \
             patch.object(agent, "calculate", wraps=agent.calculate) as calculator_spy:
            paused = graph.invoke({"request": "Calculate 2 + 2 and save the answer to answer.txt", "task_thread_id": thread}, config={"configurable": {"thread_id": thread}})
            self.assertTrue(paused.get("__interrupt__"))
            self.assertFalse((Path(self.temp.name) / "answer.txt").exists())
            approval_id = paused["__interrupt__"][0].value["approval_id"]
            approval_request = self.approvals.get(approval_id)
            self.assertIn(generated_report, approval_request.description)
            self.assertNotIn("$ref:", approval_request.description)
            self.assertEqual(calculator_spy.call_count, 1)
            completed = graph.invoke(Command(resume="APPROVED"), config={"configurable": {"thread_id": thread}})
        saved = Path(self.temp.name) / "answer.txt"
        self.assertTrue(saved.is_file())
        self.assertEqual(saved.read_text(encoding="utf-8"), generated_report)
        self.assertEqual(create_calls, [("answer.txt", generated_report)])
        self.assertEqual(approval_request.arguments, {"filename": "answer.txt", "content": generated_report})
        self.assertEqual(create_calls[0], (approval_request.arguments["filename"], approval_request.arguments["content"]))
        read_spy.assert_called_once_with("answer.txt")
        create_spy.assert_called_once()
        self.assertEqual(calculator_spy.call_count, 1, "resuming must not repeat a completed task")
        self.assertEqual(completed["task_status"], "COMPLETED")
        self.assertEqual([record["status"] for record in completed["task_records"]], ["COMPLETED"] * 4)
        self.assertEqual(completed["task_records"][-1]["result"], generated_report)


if __name__ == "__main__":
    unittest.main()

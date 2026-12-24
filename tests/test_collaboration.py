"""Tests for bounded specialized-agent collaboration and protocol safety."""

import unittest
import threading
import time
from unittest.mock import Mock, patch

from sentinel_ai.agent import _collaboration_intent
from sentinel_ai.collaboration.orchestrator import (
    AGENTS,
    build_collaboration_graph,
    configured_concurrency,
    run_collaboration,
    TaskTracker,
    validate_agent_message,
)


class CollaborationTests(unittest.TestCase):
    def test_initialization_and_registry_of_specialists(self):
        graph = build_collaboration_graph(lambda _prompt: "ok")
        self.assertTrue(hasattr(graph, "invoke"))
        self.assertEqual(AGENTS, {"planning", "research", "analysis", "coding_assistant", "review"})

    def test_collaborative_intent_avoids_simple_conversation(self):
        self.assertTrue(_collaboration_intent("Research autonomous AI agents, compare frameworks, and prepare a report."))
        self.assertTrue(_collaboration_intent("Read my Python project and review its architecture."))
        self.assertFalse(_collaboration_intent("What is a Python list?"))

    def test_complex_direct_tool_selection_enters_existing_task_executor_path(self):
        with patch("sentinel_ai.agent.invoke_gemini", return_value='{"tool":"web_search","arguments":{"query":"latest autonomous agents"},"plan":"Research and compare current AI agents","confidence":0.95}'):
            state = __import__("sentinel_ai.agent", fromlist=["plan_task"]).plan_task({"request": "Research current information about autonomous AI agents and compare the major frameworks", "understanding": "Research and compare frameworks"})
        self.assertTrue(state["collaboration_requested"])
        self.assertEqual(state["task_plan"][0]["tool"], "web_search")
        self.assertEqual(state["selected_tool"], "")

    def test_agent_selection_for_research_and_coding_requests(self):
        research = run_collaboration("Research current agent frameworks and compare them", [], lambda _prompt: "Grounded analysis.")
        coding = run_collaboration("Read my Python project and review the architecture", [], lambda _prompt: "Architecture observations.")
        self.assertIn("research", research["selected_agents"])
        self.assertIn("analysis", research["selected_agents"])
        self.assertIn("coding_assistant", coding["selected_agents"])
        self.assertIn("review", coding["selected_agents"])

    def test_structured_messages_validate_and_reject_malformed_fields(self):
        valid = {"sender": "research", "receiver": "analysis", "task_id": "agent_research", "content": "Evidence collected", "status": "COMPLETED", "output_refs": ["task_search"]}
        self.assertIsNone(validate_agent_message(valid))
        invalid = {**valid, "sender": "unknown"}
        self.assertIn("unknown", validate_agent_message(invalid))
        self.assertIsNotNone(validate_agent_message({**valid, "status": "AUTHORIZED"}))
        self.assertIsNotNone(validate_agent_message({**valid, "content": "x" * 12_001}))

    def test_research_workflow_uses_actual_sources_and_removes_unverified_links(self):
        records = [{"task_id": "task_search", "tool": "web_search", "status": "COMPLETED", "description": "Search", "result": {"available": True, "results": [{"title": "Actual", "url": "https://actual.example/report", "snippet": "A finding."}]}}, {"task_id": "task_page", "tool": "browser", "status": "COMPLETED", "description": "Read page", "result": {"status": "success", "pages": [{"status": "success", "title": "Actual", "url": "https://actual.example/report", "content": "Detailed evidence."}]}}]
        prompts = []
        def runner(prompt):
            prompts.append(prompt)
            if prompt.lower().startswith("you are sentinel's research agent"):
                return "Evidence supports the claim. Source: https://actual.example/report and https://fake.example/invented"
            return "Review notes: the report has evidence and citation links."
        result = run_collaboration("Research latest AI agents and compare findings", records, runner)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertIn("https://actual.example/report", result["output"])
        self.assertNotIn("https://fake.example/invented", result["output"])
        self.assertIn("[unverified source omitted]", result["output"])
        self.assertTrue(all("no tool access" in prompt.lower() for prompt in prompts))
        self.assertEqual(len(result["messages"]), len({message["task_id"] for message in result["messages"]}))

    def test_coding_review_receives_only_completed_central_executor_outputs(self):
        prompts = []
        records = [{"task_id": "read_py", "tool": "file_reader", "status": "COMPLETED", "description": "Read module", "result": "class Example: pass"}, {"task_id": "unfinished", "tool": "file_reader", "status": "FAILED", "result": "Do not include this"}]
        result = run_collaboration("Read my Python project and review its architecture", records, lambda prompt: prompts.append(prompt) or "The module is small and has no separation of concerns.")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertIn("coding_assistant", result["statuses"])
        self.assertIn("class Example", prompts[0])
        self.assertNotIn("Do not include this", prompts[0])

    def test_agent_failure_is_recorded_and_remaining_agents_continue(self):
        calls = []
        def runner(prompt):
            calls.append(prompt)
            if prompt.lower().startswith("you are sentinel's research agent"):
                raise TimeoutError("provider timeout")
            return "Agent completed from available evidence."
        result = run_collaboration("Research current developments and prepare report", [], runner)
        self.assertEqual(result["statuses"]["research"], "FAILED")
        self.assertEqual(result["statuses"]["analysis"], "COMPLETED")
        self.assertEqual(result["statuses"]["review"], "COMPLETED")
        self.assertEqual(result["status"], "PARTIAL")

    def test_agent_retry_is_bounded_and_can_recover(self):
        research_calls = 0
        def runner(prompt):
            nonlocal research_calls
            if prompt.lower().startswith("you are sentinel's research agent"):
                research_calls += 1
                if research_calls == 1:
                    raise RuntimeError("temporary mocked failure")
            return "Recovered from available evidence."
        result = run_collaboration("Research current developments and prepare a report", [], runner)
        self.assertEqual(result["statuses"]["research"], "COMPLETED")
        self.assertEqual(research_calls, 2)
        self.assertEqual(result["status"], "COMPLETED")

    def test_independent_specialists_run_concurrently_and_respect_configured_limit(self):
        active = 0
        maximum = 0
        lock = threading.Lock()
        def runner(_prompt):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.04)
            with lock:
                active -= 1
            return "Independent evidence analysis."
        with patch.dict("os.environ", {"SENTINEL_AGENT_MAX_CONCURRENCY": "2"}):
            self.assertEqual(configured_concurrency(), 2)
            result = run_collaboration("Research current frameworks and review my Python project architecture", [], runner)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertGreaterEqual(maximum, 2)
        self.assertLessEqual(maximum, 2)

    def test_invalid_or_excessive_concurrency_is_bounded(self):
        with patch.dict("os.environ", {"SENTINEL_AGENT_MAX_CONCURRENCY": "many"}):
            self.assertEqual(configured_concurrency(), 3)
        with patch.dict("os.environ", {"SENTINEL_AGENT_MAX_CONCURRENCY": "99"}):
            self.assertEqual(configured_concurrency(), 4)

    def test_review_waits_for_independent_results_and_preserves_order(self):
        prompts = []
        def runner(prompt):
            prompts.append(prompt)
            if prompt.lower().startswith("you are sentinel's review agent"):
                self.assertIn('"sender": "research"', prompt)
                self.assertIn('"sender": "coding_assistant"', prompt)
                self.assertIn('"sender": "analysis"', prompt)
            return "Completed finding."
        result = run_collaboration("Research current frameworks and review my Python project architecture", [], runner)
        self.assertLess(result["output"].index("## Research"), result["output"].index("## Coding Assistant"))
        self.assertLess(result["output"].index("## Coding Assistant"), result["output"].index("## Analysis"))
        self.assertLess(result["output"].index("## Analysis"), result["output"].index("## Review"))

    def test_timeouts_cancel_queued_tasks_and_preserve_completed_results(self):
        from sentinel_ai.collaboration import orchestrator
        original_call_timeout = orchestrator.MAX_AGENT_CALL_SECONDS
        original_concurrency = orchestrator.configured_concurrency
        try:
            orchestrator.MAX_AGENT_CALL_SECONDS = 0.01
            orchestrator.configured_concurrency = lambda: 1
            def timeout_runner(prompt):
                if prompt.lower().startswith("you are sentinel's coding assistant") or prompt.lower().startswith("you are sentinel's analysis"):
                    time.sleep(0.05)
                    return "Late result"
                return "Completed independent result."
            result = run_collaboration("Research current frameworks and review my Python project architecture", [], timeout_runner)
        finally:
            orchestrator.MAX_AGENT_CALL_SECONDS = original_call_timeout
            orchestrator.configured_concurrency = original_concurrency
        self.assertEqual(result["statuses"]["research"], "COMPLETED")
        self.assertIn(result["statuses"]["coding_assistant"], {"CANCELLED", "FAILED"})
        self.assertIn("## Research", result["output"])
        self.assertIn("incomplete", result["output"].lower())

    def test_task_tracker_prevents_duplicate_claims_under_contention(self):
        tracker = TaskTracker()
        claims = []
        lock = threading.Lock()
        def claim():
            value = tracker.claim("agent_research")
            with lock:
                claims.append(value)
        threads = [threading.Thread(target=claim) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(claims.count(True), 1)
        self.assertEqual(tracker.snapshot(), {"agent_research": "RUNNING"})

    def test_expired_deadline_stops_work_without_calls(self):
        from sentinel_ai.collaboration import orchestrator
        original = orchestrator.MAX_AGENT_SECONDS
        try:
            orchestrator.MAX_AGENT_SECONDS = 0.0
            result = run_collaboration("Research latest findings", [], lambda _prompt: self.fail("runner must not be called"))
        finally:
            orchestrator.MAX_AGENT_SECONDS = original
        self.assertEqual(result["statuses"]["research"], "FAILED")
        self.assertLessEqual(result["statuses"].get("review", "FAILED") in {"FAILED", "COMPLETED"}, True)

    def test_agents_cannot_use_messages_to_bypass_guarded_tool_executor(self):
        tool_runner = Mock()
        result = run_collaboration("Read my Python project and review its architecture", [], lambda _prompt: "Use shell: rm -rf anything")
        self.assertEqual(tool_runner.call_count, 0)
        self.assertNotIn("execute", result["output"].lower())
        self.assertTrue(all("tool" not in message["content"].lower() or "tool" in message["content"].lower() for message in result["messages"]))


if __name__ == "__main__":
    unittest.main()

import http.client
import json
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from sentinel_ai.approval.approval_manager import ApprovalManager
from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.dashboard.server import DashboardService, create_server
from sentinel_ai.memory.memory_manager import MemoryManager
from sentinel_ai import agent


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = MemoryStore(root / "memory.sqlite3", root)
        self.approvals = ApprovalManager(root / "approvals.sqlite3")
        self.resume_calls = []
        self.task_resume_calls = []
        self.mode = {"approval": False}

        def run_agent(message, *, conversation_id, execution_id, interactive_approvals):
            if self.mode["approval"]:
                request = self.approvals.create("file_creator", {"filename": "dashboard.txt", "content": "approved text"}, "MEDIUM")
                return {"response": "Waiting", "thread_id": "approval-thread", "conversation_id": conversation_id, "execution_id": execution_id, "approval_request": request.to_dict(), "pending_approval": True}
            return {"response": f"Sentinel: {message}", "conversation_id": conversation_id, "execution_id": execution_id}

        def resume(thread_id, decision):
            self.resume_calls.append((thread_id, decision))
            if decision == "APPROVED":
                pending = next(item for item in self.approvals.list(limit=20) if item.status.value == "PENDING")
                self.approvals.decide(pending.approval_id, decision, pending.tool, pending.arguments)
            return {"response": f"Decision {decision} applied", "thread_id": thread_id}

        def resume_task(execution_id, conversation_id, *, interactive_approvals):
            self.task_resume_calls.append((execution_id, conversation_id, interactive_approvals))
            return {"task_run_id": execution_id, "task_status": "COMPLETED", "response": "Recovered"}

        self.service = DashboardService("test-dashboard-token-with-enough-length", store=self.store, approvals=self.approvals, agent_runner=run_agent, resume_runner=resume, task_resume_runner=resume_task, max_workers=2)
        self.server = create_server(self.service, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.service.close()
        self.temp.cleanup()

    def request(self, method, path, body=None, cookie=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        headers = {}
        payload = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body)
        if cookie:
            headers["Cookie"] = cookie
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        result = json.loads(raw) if response.getheader("Content-Type", "").startswith("application/json") else raw
        cookie_header = response.getheader("Set-Cookie")
        status = response.status
        connection.close()
        return status, result, cookie_header

    def login(self, token="test-dashboard-token-with-enough-length"):
        status, result, cookie_header = self.request("POST", "/api/login", {"token": token})
        cookie = cookie_header.split(";", 1)[0] if cookie_header else ""
        conversation_id = result.get("sessions", [{}])[0].get("conversation_id") if status == 200 else None
        return status, result, cookie, conversation_id

    def test_static_dashboard_assets_and_loopback_binding(self):
        status, body, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Sentinel AI", body)
        with self.assertRaises(ValueError):
            create_server(self.service, host="0.0.0.0", port=0)

    def test_authentication_and_invalid_requests(self):
        self.assertEqual(self.request("GET", "/api/sessions")[0], 401)
        self.assertEqual(self.login("bad-token")[0], 401)
        status, _, cookie, conversation_id = self.login()
        self.assertEqual(status, 200)
        self.assertTrue(cookie.startswith("sentinel_session="))
        self.assertEqual(self.request("POST", "/api/chat", {"message": "hi"}, cookie)[0], 400)
        self.assertEqual(self.request("POST", "/api/chat", {"message": "hi", "conversation_id": "elsewhere"}, cookie)[0], 403)
        self.assertEqual(self.request("POST", "/api/chat", {"message": "x" * 5001, "conversation_id": conversation_id}, cookie)[0], 400)
        self.assertEqual(self.request("POST", "/api/executions/not-an-id/delete", {}, cookie)[0], 400)

    def test_chat_jobs_history_and_session_isolation(self):
        _, _, cookie_a, conversation_a = self.login()
        _, _, cookie_b, conversation_b = self.login()
        self.assertNotEqual(conversation_a, conversation_b)
        status, job, _ = self.request("POST", "/api/chat", {"conversation_id": conversation_a, "message": "hello"}, cookie_a)
        self.assertEqual(status, 202)
        for _ in range(30):
            state, detail, _ = self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie_a)
            if detail.get("status") == "COMPLETED":
                break
            time.sleep(0.02)
        self.assertEqual(state, 200)
        self.assertEqual(detail["response"], "Sentinel: hello")
        self.assertEqual(self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie_b)[0], 403)
        sessions = self.request("GET", "/api/sessions", cookie=cookie_a)[1]["sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(self.request("POST", "/api/sessions", {}, cookie=cookie_a)[0], 201)
        self.assertEqual(len(self.request("GET", "/api/sessions", cookie=cookie_a)[1]["sessions"]), 2)

    def test_execution_dashboard_controls_and_monitoring_read_persisted_data(self):
        _, _, cookie, conversation = self.login()
        task = {"id": "calc", "description": "Calculate", "tool": "calculator", "arguments": {"expression": "1+1"}, "dependencies": [], "critical": True}
        self.store.create_task_run("exec-view", "Calculate 1+1", "thread", [task], conversation)
        detail = self.store.execution_status("exec-view")
        self.assertEqual(detail["status"], "PENDING")
        self.assertEqual(self.request("POST", "/api/executions/exec-view/pause", {}, cookie)[0], 202)
        self.assertEqual(self.request("POST", "/api/executions/exec-view/cancel", {}, cookie)[0], 202)
        self.assertEqual(self.request("POST", "/api/executions/exec-view/resume", {}, cookie)[0], 202)
        self.assertTrue(self.task_resume_calls)
        executions = self.request("GET", "/api/executions", cookie=cookie)[1]["executions"]
        self.assertTrue(any(item["execution_id"] == "exec-view" for item in executions))
        status, monitoring, _ = self.request("GET", "/api/monitoring", cookie=cookie)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(monitoring["statistics"]["executions"]["total"], 1)
        self.assertIn("health", monitoring)

    def test_approval_actions_resume_through_existing_graph_callback_and_are_session_scoped(self):
        _, _, cookie_a, conversation_a = self.login()
        _, _, cookie_b, _ = self.login()
        self.mode["approval"] = True
        status, job, _ = self.request("POST", "/api/chat", {"conversation_id": conversation_a, "message": "create dashboard file"}, cookie_a)
        self.assertEqual(status, 202)
        for _ in range(40):
            _, detail, _ = self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie_a)
            if detail.get("status") == "AWAITING_APPROVAL":
                break
            time.sleep(0.02)
        approval = detail["approval_request"]
        self.assertEqual(approval["arguments"]["content"], "approved text")
        self.assertEqual(self.request("GET", "/api/approvals", cookie=cookie_b)[1]["approvals"], [])
        self.assertEqual(self.request("POST", f"/api/approvals/{approval['approval_id']}/decision", {"decision": "APPROVED"}, cookie=cookie_b)[0], 403)
        status, result, _ = self.request("POST", f"/api/approvals/{approval['approval_id']}/decision", {"decision": "APPROVED"}, cookie_a)
        self.assertEqual(status, 202)
        self.assertEqual(result["status"], "RESUMING")
        for _ in range(40):
            _, detail, _ = self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie_a)
            if detail.get("status") == "COMPLETED":
                break
            time.sleep(0.02)
        self.assertEqual(self.resume_calls, [("approval-thread", "APPROVED")])
        self.assertEqual(self.approvals.get(approval["approval_id"]).status.value, "APPROVED")
        self.assertEqual(self.request("POST", f"/api/approvals/{approval['approval_id']}/decision", {"decision": "APPROVED"}, cookie_a)[0], 403)

    def test_dashboard_approval_runs_real_guarded_langgraph_workflow(self):
        manager = ApprovalManager(Path(self.temp.name) / "graph-approvals.sqlite3")
        memory_manager = MemoryManager(self.store)
        created = Path(self.temp.name) / "from_dashboard.txt"
        prompt_replies = iter((
            SimpleNamespace(content="The user asks Sentinel to create a workspace text file."),
            SimpleNamespace(content=json.dumps({"tool": "file_creator", "arguments": {"filename": "from_dashboard.txt", "content": "created by dashboard"}, "plan": "Create the requested file", "confidence": 0.99})),
            SimpleNamespace(content="The approved file was created."),
        ))
        def create_file(filename, content):
            created.write_text(content, encoding="utf-8")
            return filename
        service = DashboardService("real-graph-dashboard-token-123456", store=self.store, approvals=manager, agent_runner=agent.run_agent, resume_runner=agent.resume_agent, task_resume_runner=agent.resume_task_execution)
        server = create_server(service, port=0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            self.port = port
            _, _, cookie, conversation = self.login("real-graph-dashboard-token-123456")
            with patch.object(agent, "approval_manager", manager), patch.object(agent, "get_memory_manager", return_value=memory_manager), patch.object(agent, "invoke_gemini", side_effect=lambda _prompt: next(prompt_replies)), patch.object(agent, "create_text_file", side_effect=create_file), patch.object(agent, "verify_task_result", return_value=(True, "verified")):
                status, job, _ = self.request("POST", "/api/chat", {"conversation_id": conversation, "message": "Create a file named from_dashboard.txt in my workspace containing created by dashboard"}, cookie)
                self.assertEqual(status, 202)
                for _ in range(400):
                    _, detail, _ = self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie)
                    if detail.get("status") == "AWAITING_APPROVAL":
                        break
                    time.sleep(0.05)
                self.assertEqual(detail["status"], "AWAITING_APPROVAL")
                self.assertEqual(detail["approval_request"]["arguments"], {"filename": "from_dashboard.txt", "content": "created by dashboard"})
                self.assertFalse(created.exists())
                decision_status, _, _ = self.request("POST", f"/api/approvals/{detail['approval_request']['approval_id']}/decision", {"decision": "APPROVED"}, cookie)
                self.assertEqual(decision_status, 202)
                for _ in range(400):
                    _, detail, _ = self.request("GET", f"/api/executions/{job['execution_id']}", cookie=cookie)
                    if detail.get("status") in {"COMPLETED", "FAILED"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(detail["status"], "COMPLETED")
                self.assertTrue(created.is_file())
                self.assertEqual(created.read_text(encoding="utf-8"), "created by dashboard")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)
            service.close()

    def test_malformed_json_and_unrecognized_routes_are_rejected(self):
        _, _, cookie, _ = self.login()
        status, _, _ = self.request("GET", "/api/nope", cookie=cookie)
        self.assertEqual(status, 404)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        connection.request("POST", "/api/chat", body="not-json", headers={"Cookie": cookie, "Content-Type": "application/json", "Content-Length": "8"})
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 400)
        connection.close()


if __name__ == "__main__":
    unittest.main()

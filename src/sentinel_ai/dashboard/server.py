"""Authenticated, loopback-first API for the Sentinel web dashboard."""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from sentinel_ai.approval.approval_manager import ApprovalManager
from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.monitoring.observability import system_health
from sentinel_ai.security.secret_scanner import redact_secrets

WEB_ROOT = Path(__file__).with_name("web")
SESSION_TTL_SECONDS = 8 * 60 * 60
MAX_REQUEST_BYTES = 32_768


class DashboardService:
    """Session-scoped dashboard operations using Sentinel's existing backend APIs."""

    def __init__(self, token: str, *, store: MemoryStore | None = None, approvals: ApprovalManager | None = None, agent_runner: Callable | None = None, resume_runner: Callable | None = None, task_resume_runner: Callable | None = None, max_workers: int = 4):
        if not isinstance(token, str) or not 24 <= len(token) <= 512:
            raise ValueError("SENTINEL_DASHBOARD_TOKEN must be configured with 24 to 512 characters.")
        if not 1 <= max_workers <= 8:
            raise ValueError("Dashboard worker limit must be from 1 to 8.")
        self.token = token
        self.store = store or MemoryStore()
        if approvals is None or agent_runner is None or resume_runner is None:
            from sentinel_ai import agent
            approvals = approvals or agent.approval_manager
            agent_runner = agent_runner or agent.run_agent
            resume_runner = resume_runner or agent.resume_agent
            task_resume_runner = task_resume_runner or agent.resume_task_execution
        else:
            self.task_resume_runner = task_resume_runner
        self.task_resume_runner = task_resume_runner
        self.approvals = approvals
        self.agent_runner = agent_runner
        self.resume_runner = resume_runner
        self._lock = threading.RLock()
        self._graph_lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._approval_threads: dict[str, str] = {}
        self._login_failures: dict[str, tuple[int, float]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sentinel-dashboard")

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def authenticate(self, token: Any) -> str | None:
        if not isinstance(token, str) or not hmac.compare_digest(self.token, token):
            return None
        session_id = secrets.token_urlsafe(32)
        conversation_id = "web-" + secrets.token_urlsafe(18)
        with self._lock:
            for stale in [key for key, value in self._sessions.items() if value["expires"] <= time.time()]:
                self._sessions.pop(stale, None)
            self._sessions[session_id] = {"expires": time.time() + SESSION_TTL_SECONDS, "conversations": {conversation_id}, "created": time.time()}
        return session_id

    def login_allowed(self, peer: str) -> bool:
        with self._lock:
            count, since = self._login_failures.get(peer, (0, time.time()))
            if time.time() - since > 60:
                self._login_failures[peer] = (0, time.time())
                return True
            return count < 10

    def record_login_failure(self, peer: str) -> None:
        with self._lock:
            count, since = self._login_failures.get(peer, (0, time.time()))
            if time.time() - since > 60:
                count, since = 0, time.time()
            self._login_failures[peer] = (count + 1, since)

    def session(self, session_id: str | None) -> dict[str, Any] | None:
        if not session_id:
            return None
        with self._lock:
            value = self._sessions.get(session_id)
            if not value:
                return None
            if value["expires"] <= time.time():
                self._sessions.pop(session_id, None)
                return None
            value["expires"] = time.time() + SESSION_TTL_SECONDS
            return value

    def logout(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def create_conversation(self, session_id: str) -> dict[str, str]:
        if self.session(session_id) is None:
            raise PermissionError("Dashboard session expired.")
        conversation_id = "web-" + secrets.token_urlsafe(18)
        with self._lock:
            self._sessions[session_id]["conversations"].add(conversation_id)
        return {"conversation_id": conversation_id, "title": "New conversation"}

    def conversations(self, session_id: str) -> list[dict[str, str]]:
        session = self.session(session_id)
        if session is None:
            raise PermissionError("Dashboard session expired.")
        return [{"conversation_id": item, "title": item.replace("web-", "Conversation ")} for item in sorted(session["conversations"])]

    def owns_conversation(self, session_id: str, conversation_id: str) -> bool:
        session = self.session(session_id)
        return bool(session and conversation_id in session["conversations"])

    def start_chat(self, session_id: str, conversation_id: Any, message: Any) -> dict[str, Any]:
        if not isinstance(conversation_id, str) or not self.owns_conversation(session_id, conversation_id):
            raise PermissionError("Conversation is not available in this dashboard session.")
        if not isinstance(message, str) or not message.strip() or len(message) > 5000:
            raise ValueError("Message must contain 1 to 5000 characters.")
        execution_id = secrets.token_urlsafe(20)
        job = {"execution_id": execution_id, "conversation_id": conversation_id, "message": redact_secrets(message.strip()), "status": "PENDING", "stage": "Queued", "created_at": time.time(), "updated_at": time.time(), "thread_id": None, "approval_request": None, "result": None, "error": None}
        with self._lock:
            self._jobs[execution_id] = job
        self._executor.submit(self._run_chat, execution_id)
        return self._public_job(job)

    @staticmethod
    def _public_job(job: dict) -> dict[str, Any]:
        end_time = job.get("updated_at", time.time()) if job.get("status") in {"COMPLETED", "FAILED", "CANCELLED", "BLOCKED", "PAUSED", "AWAITING_APPROVAL"} else time.time()
        return {key: value for key, value in job.items() if key not in {"message", "result", "approval_request"}} | {"objective": redact_secrets(job.get("message", "")), "duration_seconds": round(max(0.0, end_time - job.get("created_at", end_time)), 3), "approval_request": redact_secrets(job.get("approval_request")) if job.get("approval_request") else None, "response": redact_secrets((job.get("result") or {}).get("response", ""))}

    def _set_job(self, execution_id: str, **values) -> None:
        with self._lock:
            job = self._jobs.get(execution_id)
            if job:
                job.update(values, updated_at=time.time())

    def _run_chat(self, execution_id: str) -> None:
        with self._lock:
            job = self._jobs.get(execution_id)
            if not job:
                return
            request, conversation_id = job["message"], job["conversation_id"]
        self._set_job(execution_id, status="RUNNING", stage="Understanding request")
        try:
            with self._graph_lock:
                result = self.agent_runner(request, conversation_id=conversation_id, execution_id=execution_id, interactive_approvals=False)
            self._finish_job(execution_id, result)
        except Exception as exc:
            self._set_job(execution_id, status="FAILED", stage="Failed", error=type(exc).__name__)

    def _finish_job(self, execution_id: str, result: dict[str, Any]) -> None:
        pending = bool(result.get("pending_approval"))
        with self._lock:
            job = self._jobs.get(execution_id)
            if not job:
                return
            job.update(status="AWAITING_APPROVAL" if pending else (result.get("task_status") or ("COMPLETED" if result.get("tool_result", {}).get("success", True) else "FAILED")), stage="Awaiting approval" if pending else "Completed", updated_at=time.time(), thread_id=result.get("thread_id"), approval_request=result.get("approval_request"), result=result, error=None)
            if pending and result.get("approval_request", {}).get("approval_id"):
                self._approval_threads[result["approval_request"]["approval_id"]] = execution_id

    def start_execution_resume(self, session_id: str, execution_id: str) -> dict[str, Any]:
        run = self.store.get_task_run(execution_id)
        if run is None or not self.owns_conversation(session_id, run.get("conversation_id", "")):
            raise PermissionError("Execution is not available in this dashboard session.")
        task_resume = self.task_resume_runner
        if task_resume is None:
            raise RuntimeError("Execution resume service is unavailable.")
        with self._lock:
            if execution_id in self._jobs and self._jobs[execution_id]["status"] in {"RUNNING", "PENDING", "RESUMING"}:
                raise RuntimeError("Execution is already active.")
            self._jobs[execution_id] = {"execution_id": execution_id, "conversation_id": run["conversation_id"], "message": run["objective"], "status": "RESUMING", "stage": "Resuming execution", "created_at": time.time(), "updated_at": time.time(), "thread_id": None, "approval_request": None, "result": None, "error": None}
        self._executor.submit(self._resume_execution, execution_id, run["conversation_id"])
        return self._public_job(self._jobs[execution_id])

    def _resume_execution(self, execution_id: str, conversation_id: str) -> None:
        try:
            with self._graph_lock:
                result = self.task_resume_runner(execution_id, conversation_id, interactive_approvals=False)
            self._finish_job(execution_id, result)
        except Exception as exc:
            self._set_job(execution_id, status="FAILED", stage="Recovery failed", error=type(exc).__name__)

    def approve(self, session_id: str, approval_id: str, decision: str) -> dict[str, Any]:
        if decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("Decision must be APPROVED or REJECTED.")
        with self._lock:
            execution_id = self._approval_threads.get(approval_id)
            job = self._jobs.get(execution_id) if execution_id else None
            if not job or job["status"] != "AWAITING_APPROVAL" or not self.owns_conversation(session_id, job["conversation_id"]):
                raise PermissionError("Approval is stale or does not belong to this dashboard session. Resume the execution to request fresh approval.")
            thread_id = job["thread_id"]
            job["status"] = "RESUMING"
            job["stage"] = "Applying approval through guarded workflow"
        self._executor.submit(self._resume_approval, execution_id, thread_id, decision)
        return {"execution_id": execution_id, "status": "RESUMING"}

    def _resume_approval(self, execution_id: str, thread_id: str, decision: str) -> None:
        try:
            with self._graph_lock:
                result = self.resume_runner(thread_id, decision)
            self._finish_job(execution_id, result)
        except Exception as exc:
            self._set_job(execution_id, status="FAILED", stage="Approval resume failed", error=type(exc).__name__)

    def list_executions(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        session = self.session(session_id)
        if session is None:
            raise PermissionError("Dashboard session expired.")
        runs = self.store.recent_task_runs(min(max(limit, 1), 100))
        by_id = {run["id"]: run for run in runs if run.get("conversation_id") in session["conversations"]}
        with self._lock:
            jobs = [self._public_job(job) for job in self._jobs.values() if job["conversation_id"] in session["conversations"]]
        persisted_ids = set(by_id)
        for job in jobs:
            job["controllable"] = job["execution_id"] in persisted_ids
            events = self.store.observability_events(20, execution_id=job["execution_id"])
            if events:
                job["stage"] = _stage(events[0]["event"], job["stage"])
            if job["execution_id"] in by_id:
                job["tasks"] = by_id[job["execution_id"]].get("tasks", [])
                by_id.pop(job["execution_id"], None)
        persisted = []
        for run in by_id.values():
            details = self.store.execution_status(run["id"])
            try:
                duration = max(0.0, (datetime.fromisoformat(run["updated_at"]) - datetime.fromisoformat(run["started_at"])).total_seconds())
            except (TypeError, ValueError):
                duration = 0.0
            persisted.append({"execution_id": run["id"], "conversation_id": run.get("conversation_id"), "status": run["status"], "stage": run["status"].title(), "controllable": True, "objective": redact_secrets(run["objective"]), "started_at": run["started_at"], "updated_at": run["updated_at"], "duration_seconds": round(duration, 3), "tasks": details["tasks"] if details else []})
        def sort_time(item):
            value = item.get("updated_at", 0)
            if isinstance(value, (int, float)):
                return float(value)
            try:
                return datetime.fromisoformat(value).timestamp()
            except (ValueError, TypeError):
                return 0.0
        return sorted(jobs + persisted, key=sort_time, reverse=True)[:limit]

    def execution_detail(self, session_id: str, execution_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(execution_id)
        if job and self.owns_conversation(session_id, job["conversation_id"]):
            result = self._public_job(job)
            run = self.store.execution_status(execution_id)
            result["controllable"] = run is not None
            if run:
                result["tasks"] = run["tasks"]
                result["objective"] = redact_secrets(run["objective"])
            result["events"] = self.store.observability_events(50, execution_id=execution_id)
            return result
        run = self.store.execution_status(execution_id)
        if run is None or not self.owns_conversation(session_id, run.get("conversation_id", "")):
            raise PermissionError("Execution is not available in this dashboard session.")
        try:
            duration = max(0.0, (datetime.fromisoformat(run["updated_at"]) - datetime.fromisoformat(run["started_at"])).total_seconds())
        except (TypeError, ValueError):
            duration = 0.0
        return {"execution_id": execution_id, "conversation_id": run.get("conversation_id"), "status": run["status"], "controllable": True, "objective": redact_secrets(run["objective"]), "started_at": run["started_at"], "updated_at": run["updated_at"], "duration_seconds": round(duration, 3), "tasks": run["tasks"], "events": self.store.observability_events(50, execution_id=execution_id)}

    def control_execution(self, session_id: str, execution_id: str, action: str) -> dict[str, Any]:
        run = self.store.get_task_run(execution_id)
        if run is None or not self.owns_conversation(session_id, run.get("conversation_id", "")):
            raise PermissionError("Execution is not available in this dashboard session.")
        if action == "pause":
            changed = self.store.pause_execution(execution_id)
        elif action == "cancel":
            changed = self.store.cancel_execution(execution_id)
        elif action == "resume":
            return self.start_execution_resume(session_id, execution_id)
        else:
            raise ValueError("Execution action is invalid.")
        if not changed:
            raise RuntimeError("Execution cannot enter the requested state.")
        status = self.store.get_task_run(execution_id)["status"]
        with self._lock:
            job = self._jobs.get(execution_id)
            if job:
                job.update(status=status, stage=f"Execution {status.lower()}", updated_at=time.time())
        return {"execution_id": execution_id, "status": status}

    def approvals_history(self, session_id: str) -> list[dict[str, Any]]:
        session = self.session(session_id)
        if session is None:
            raise PermissionError("Dashboard session expired.")
        owned = set()
        with self._lock:
            for approval_id, execution_id in self._approval_threads.items():
                job = self._jobs.get(execution_id)
                if job and job["conversation_id"] in session["conversations"]:
                    owned.add(approval_id)
        return [item.to_dict() for item in self.approvals.list(limit=100) if item.approval_id in owned]

    def monitoring(self) -> dict[str, Any]:
        snapshot = self.store.monitoring_snapshot()
        return {"health": system_health(self.store), "statistics": snapshot, "recent_errors": self.store.observability_events(20, errors_only=True)}


def _stage(event: str, current: str) -> str:
    names = {"request_received": "Request received", "understanding_started": "Understanding request", "planning_started": "Planning task", "tool_selected": "Tool selected", "tool_execution": "Executing tool", "task_started": "Executing task", "task_completed": "Task completed", "model_api_failure": "Model request failed", "execution_completed": "Completed"}
    return names.get(event, current)


def create_server(service: DashboardService, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Dashboard binds to loopback only by default.")

    class Handler(BaseHTTPRequestHandler):
        server_version = "SentinelDashboard/1"

        def log_message(self, _format, *_args):
            return

        def _send(self, status: int, data: Any, cookie: str | None = None, content_type: str = "application/json; charset=utf-8"):
            body = data if isinstance(data, bytes) else json.dumps(redact_secrets(data), ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("Content-Length is invalid.") from None
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body size is invalid.")
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise ValueError("Content-Type must be application/json.")
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError("Request body must be a JSON object.")
            return value

        def _cookie_session(self) -> str | None:
            try:
                cookie = SimpleCookie(self.headers.get("Cookie", ""))
                return cookie["sentinel_session"].value if "sentinel_session" in cookie else None
            except Exception:
                return None

        def _auth(self) -> str | None:
            session_id = self._cookie_session()
            return session_id if service.session(session_id) else None

        def do_GET(self):
            assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.css": ("app.css", "text/css; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8")}
            if self.path in assets:
                filename, mime = assets[self.path]
                try:
                    self._send(200, (WEB_ROOT / filename).read_bytes(), content_type=mime)
                except OSError:
                    self._send(500, {"error": "Dashboard asset unavailable."})
                return
            session_id = self._auth()
            if not session_id:
                self._send(401, {"error": "Authentication required."})
                return
            try:
                if self.path == "/api/sessions":
                    self._send(200, {"sessions": service.conversations(session_id)})
                elif self.path.startswith("/api/conversations/") and self.path.endswith("/messages"):
                    conversation_id = self.path[len("/api/conversations/"):-len("/messages")].strip("/")
                    if not service.owns_conversation(session_id, conversation_id):
                        self._send(403, {"error": "Conversation is not available."}); return
                    from sentinel_ai.memory.conversation_manager import ConversationManager
                    messages = service.store.recent_messages(conversation_id, 100)
                    self._send(200, {"messages": messages})
                elif self.path == "/api/executions":
                    self._send(200, {"executions": service.list_executions(session_id)})
                elif self.path.startswith("/api/executions/"):
                    execution_id = self.path.removeprefix("/api/executions/")
                    self._send(200, service.execution_detail(session_id, execution_id))
                elif self.path == "/api/approvals":
                    self._send(200, {"approvals": service.approvals_history(session_id)})
                elif self.path == "/api/monitoring":
                    self._send(200, service.monitoring())
                else:
                    self._send(404, {"error": "Endpoint not found."})
            except PermissionError as exc:
                self._send(403, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": "Dashboard request failed safely.", "exception_class": type(exc).__name__})

        def do_POST(self):
            if self.path == "/api/login":
                try:
                    peer = self.client_address[0]
                    if not service.login_allowed(peer):
                        self._send(429, {"error": "Too many login attempts. Try again in one minute."})
                        return
                    body = self._body()
                    if set(body) != {"token"}:
                        raise ValueError("Login request fields are invalid.")
                    session_id = service.authenticate(body.get("token"))
                    if not session_id:
                        service.record_login_failure(peer)
                        self._send(401, {"error": "Invalid dashboard credentials."})
                        return
                    self._send(200, {"sessions": service.conversations(session_id)}, f"sentinel_session={session_id}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL_SECONDS}")
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send(400, {"error": str(exc)})
                return
            session_id = self._auth()
            if not session_id:
                self._send(401, {"error": "Authentication required."}); return
            try:
                body = self._body()
                if self.path == "/api/logout":
                    if body:
                        raise ValueError("Logout request must be empty.")
                    service.logout(session_id)
                    self._send(200, {"ok": True}, "sentinel_session=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0")
                elif self.path == "/api/sessions":
                    if body:
                        raise ValueError("Conversation creation request must be empty.")
                    self._send(201, service.create_conversation(session_id))
                elif self.path == "/api/chat":
                    if set(body) != {"conversation_id", "message"}:
                        self._send(400, {"error": "Chat request fields are invalid."}); return
                    self._send(202, service.start_chat(session_id, body.get("conversation_id"), body.get("message")))
                elif self.path.startswith("/api/approvals/") and self.path.endswith("/decision"):
                    if set(body) != {"decision"}:
                        self._send(400, {"error": "Approval decision request fields are invalid."}); return
                    approval_id = self.path[len("/api/approvals/"):-len("/decision")].strip("/")
                    self._send(202, service.approve(session_id, approval_id, body.get("decision")))
                elif self.path.startswith("/api/executions/"):
                    if body:
                        self._send(400, {"error": "Execution control request must be empty."}); return
                    parts = self.path.strip("/").split("/")
                    if len(parts) != 4 or parts[0] != "api" or parts[1] != "executions":
                        self._send(404, {"error": "Endpoint not found."}); return
                    action = parts[3]
                    if action not in {"pause", "resume", "cancel"}:
                        self._send(400, {"error": "Execution action is invalid."}); return
                    self._send(202, service.control_execution(session_id, parts[2], action))
                else:
                    self._send(404, {"error": "Endpoint not found."})
            except PermissionError as exc:
                self._send(403, {"error": str(exc)})
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            except RuntimeError as exc:
                self._send(409, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": "Dashboard action failed safely.", "exception_class": type(exc).__name__})

    return ThreadingHTTPServer((host, port), Handler)

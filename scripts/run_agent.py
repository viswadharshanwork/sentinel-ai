"""Start one Sentinel request with validated configuration and cooperative shutdown."""

import signal

from sentinel_ai.config import ConfigurationError, validate_startup
from sentinel_ai.memory.memory_store import MemoryStore
from sentinel_ai.runtime.health import check_workspace
from sentinel_ai.runtime.database import check_database
from sentinel_ai.runtime.logging_setup import configure_logging
from sentinel_ai.runtime.lifecycle import lifecycle


def main() -> int:
    try:
        settings = validate_startup()
        configure_logging(settings)
        workspace_check = check_workspace(settings.workspace)
        if not workspace_check["ok"]:
            raise RuntimeError("Sentinel workspace health check failed.")
        store = MemoryStore(settings.memory_database, settings.workspace)
        database_check = store.check_integrity()
        if not database_check["ok"]:
            raise RuntimeError("Sentinel memory database integrity or schema check failed.")
        settings.state_directory.mkdir(parents=True, exist_ok=True)
        approval_db = settings.state_directory / "approvals.sqlite3"
        checkpoint_db = settings.state_directory / "checkpoints-v2.sqlite3"
        if approval_db.exists() and not check_database(approval_db, {"approvals"})["ok"]:
            raise RuntimeError("Sentinel approval database integrity or schema check failed.")
        if checkpoint_db.exists() and not check_database(checkpoint_db, {"graph_state"})["ok"]:
            raise RuntimeError("Sentinel checkpoint database integrity or schema check failed.")
        print("Sentinel startup checks passed (configuration, workspace, SQLite schema/integrity).")
        print(f"Gemini API key: {'configured' if settings.model_api_key_configured else 'not configured'}; provider connectivity: not checked.")
        unfinished = len([run for run in store.recent_task_runs(100) if run["status"] in {"PENDING", "RUNNING", "PAUSED"}])
        print(f"Interrupted executions available for explicit recovery: {unfinished}.")
        from sentinel_ai.agent import run_agent
        from sentinel_ai.llm_config import MissingAPIKeyError
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 1
    except Exception as exc:
        print(f"Startup check failed safely ({type(exc).__name__}).")
        return 1

    def request_shutdown(_signum=None, _frame=None):
        lifecycle.request_shutdown(timeout=0)
        print("Shutdown requested; active work will stop at a safe boundary.", flush=True)

    previous_sigint = signal.signal(signal.SIGINT, request_shutdown)
    previous_sigterm = signal.signal(signal.SIGTERM, request_shutdown) if hasattr(signal, "SIGTERM") else None
    try:
        if lifecycle.shutdown_requested:
            return 130
        request = input("You: ").strip()
        if not request:
            print("Please enter a non-empty request.")
            return 1
        try:
            result = run_agent(request)
        except MissingAPIKeyError as exc:
            print(f"Configuration error: {exc}")
            return 1
        except Exception as exc:
            print(f"Sentinel AI could not complete the request ({type(exc).__name__}).")
            return 1
        print("\nSentinel AI:")
        print(result.get("response") or "[No text response received.]")
        print("\n================================")
        return 0
    except (EOFError, KeyboardInterrupt):
        request_shutdown()
        print("Sentinel AI stopped; pending approvals remain persisted and are not approved automatically.")
        return 130
    finally:
        lifecycle.request_shutdown(timeout=5)
        signal.signal(signal.SIGINT, previous_sigint)
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())

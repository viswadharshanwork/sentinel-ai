"""Run the local-only authenticated Sentinel dashboard."""

import os
import signal

from sentinel_ai.config import validate_startup
from sentinel_ai.dashboard.server import DashboardService, create_server
from sentinel_ai.runtime.logging_setup import configure_logging
from sentinel_ai.runtime.lifecycle import lifecycle


def main() -> int:
    settings = validate_startup()
    configure_logging(settings)
    token = os.getenv("SENTINEL_DASHBOARD_TOKEN", "")
    if not token:
        print("Dashboard startup error: set SENTINEL_DASHBOARD_TOKEN in the process environment.")
        return 1
    if not 24 <= len(token) <= 512:
        print("Dashboard startup error: SENTINEL_DASHBOARD_TOKEN must be 24 to 512 characters.")
        return 1
    service = DashboardService(token)
    try:
        health = service.monitoring()["health"]
        if health["overall"] != "ok":
            print("Dashboard startup check failed; inspect SQLite, workspace, and configuration health.")
            service.close()
            return 1
    except Exception as exc:
        print(f"Dashboard startup check failed safely ({type(exc).__name__}).")
        service.close()
        return 1
    server = create_server(service, host="127.0.0.1", port=settings.dashboard_port)
    print(f"Sentinel dashboard listening on http://127.0.0.1:{server.server_address[1]}")
    print("Dashboard access is authenticated and bound to loopback.")
    def stop_signal(_signum, _frame):
        lifecycle.request_shutdown(timeout=0)
        raise KeyboardInterrupt
    previous_interrupt = signal.signal(signal.SIGINT, stop_signal)
    previous_terminate = signal.signal(signal.SIGTERM, stop_signal) if hasattr(signal, "SIGTERM") else None
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Dashboard shutdown requested; waiting for bounded work to finish.")
    finally:
        server.server_close()
        service.close()
        signal.signal(signal.SIGINT, previous_interrupt)
        if previous_terminate is not None:
            signal.signal(signal.SIGTERM, previous_terminate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

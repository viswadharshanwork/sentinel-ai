"""Cooperative application lifecycle and safe-boundary shutdown coordination."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from functools import wraps


class ShutdownRequested(RuntimeError):
    """Raised when a new execution is attempted after shutdown begins."""


class Lifecycle:
    def __init__(self):
        self._condition = threading.Condition()
        self._accepting = True
        self._active = 0

    @property
    def accepting(self) -> bool:
        with self._condition:
            return self._accepting

    @property
    def shutdown_requested(self) -> bool:
        return not self.accepting

    @contextmanager
    def execution(self):
        with self._condition:
            if not self._accepting:
                raise ShutdownRequested("Sentinel is shutting down and is not accepting new tasks.")
            self._active += 1
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def managed(self, function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with self.execution():
                return function(*args, **kwargs)
        return wrapped

    def request_shutdown(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            self._accepting = False
            while self._active:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def reset_for_tests(self) -> None:
        with self._condition:
            if self._active:
                raise RuntimeError("Cannot reset lifecycle while executions are active.")
            self._accepting = True


lifecycle = Lifecycle()

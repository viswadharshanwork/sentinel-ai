"""Runtime health and safe filesystem-operation checks."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path


def check_workspace(path: str | Path) -> dict:
    root = Path(path).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
            return {"ok": False, "status": "unsafe_root"}
        resolved = root.resolve()
        cleaned = cleanup_incomplete_workspace_operations(resolved)
        fd, name = tempfile.mkstemp(prefix=".sentinel-health-", dir=resolved)
        os.close(fd)
        Path(name).unlink()
        remaining = len(list(resolved.glob(".sentinel-incomplete-*.tmp")))
        return {"ok": True, "status": "accessible", "temporary_probe_cleaned": True, "stale_temporary_files_removed": cleaned, "incomplete_operations_remaining": remaining}
    except OSError as exc:
        return {"ok": False, "status": "unavailable", "exception_class": type(exc).__name__}


def cleanup_incomplete_workspace_operations(path: str | Path, *, older_than_seconds: int = 86400) -> int:
    """Remove only Sentinel-owned abandoned temp files older than one day."""
    root = Path(path).resolve()
    now = time.time()
    removed = 0
    for item in root.glob(".sentinel-incomplete-*.tmp"):
        try:
            resolved = item.resolve(strict=True)
            resolved.relative_to(root)
            if item.is_file() and not item.is_symlink() and now - item.stat().st_mtime >= older_than_seconds:
                item.unlink()
                removed += 1
        except (OSError, ValueError):
            continue
    return removed

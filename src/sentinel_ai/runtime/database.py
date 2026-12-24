"""Safe SQLite backup, integrity verification, and confirmed restoration."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


class DatabaseOperationError(RuntimeError):
    """Database maintenance failed without exposing database contents."""


def check_database(path: str | Path, required_tables: set[str] | None = None, required_migrations: set[int] | None = None) -> dict:
    database = Path(path)
    try:
        if not database.is_file():
            raise OSError("Database file is missing.")
        with closing(sqlite3.connect(database.resolve(), timeout=10)) as connection:
            result = connection.execute("PRAGMA quick_check").fetchone()[0]
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            migrations = {row[0] for row in connection.execute("SELECT version FROM schema_migrations")} if required_migrations and "schema_migrations" in tables else set()
        schema_ok = (required_tables is None or required_tables <= tables) and (required_migrations is None or required_migrations <= migrations)
        return {"ok": result == "ok" and schema_ok, "integrity": result, "schema_compatible": schema_ok}
    except (OSError, sqlite3.DatabaseError, ValueError) as exc:
        return {"ok": False, "integrity": "unavailable", "schema_compatible": False, "error_category": "database", "exception_class": type(exc).__name__}


def _safe_destination(destination: Path, workspace: Path | None) -> Path:
    target = destination.expanduser().resolve()
    if workspace is not None:
        root = workspace.expanduser().resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise DatabaseOperationError("Database maintenance destination must remain inside the configured workspace.") from None
    if target.exists() and (target.is_symlink() or getattr(target, "is_junction", lambda: False)()):
        raise DatabaseOperationError("Database maintenance destination cannot be a symlink or junction.")
    return target


def _copy_validated(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(source.resolve(), timeout=10)) as src, closing(sqlite3.connect(destination, timeout=10)) as dst:
            src.backup(dst)
            result = dst.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                raise DatabaseOperationError("SQLite backup failed integrity validation.")
        if not check_database(destination)["ok"]:
            raise DatabaseOperationError("SQLite backup failed post-copy validation.")
    except DatabaseOperationError:
        raise
    except (OSError, sqlite3.DatabaseError) as exc:
        raise DatabaseOperationError(f"SQLite backup/restore failed ({type(exc).__name__}).") from None


def _publish_new_file(source: Path, target: Path) -> None:
    """Publish without ever replacing a path that appeared concurrently."""
    try:
        os.link(source, target)
        return
    except FileExistsError:
        raise DatabaseOperationError("Backup destination already exists; no file was overwritten.") from None
    except OSError:
        pass
    try:
        with source.open("rb") as input_file, target.open("xb") as output_file:
            while block := input_file.read(1024 * 1024):
                output_file.write(block)
            output_file.flush()
            os.fsync(output_file.fileno())
    except FileExistsError:
        raise DatabaseOperationError("Backup destination already exists; no file was overwritten.") from None
    except OSError as exc:
        target.unlink(missing_ok=True)
        raise DatabaseOperationError(f"Could not publish validated backup ({type(exc).__name__}).") from None


def backup_database(source: str | Path, destination: str | Path, *, workspace: str | Path | None = None) -> Path:
    source_path = Path(source).expanduser().resolve()
    target = _safe_destination(Path(destination), Path(workspace) if workspace else None)
    if not source_path.is_file() or source_path == target:
        raise DatabaseOperationError("A distinct existing source database is required.")
    if target.exists():
        raise DatabaseOperationError("Backup destination already exists; choose a new path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".backup-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        _copy_validated(source_path, temporary)
        _publish_new_file(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def restore_database(backup: str | Path, destination: str | Path, *, confirm_overwrite: bool = False, workspace: str | Path | None = None, required_tables: set[str] | None = None, required_migrations: set[int] | None = None) -> Path:
    source = Path(backup).expanduser().resolve()
    target = _safe_destination(Path(destination), Path(workspace) if workspace else None)
    if not source.is_file() or source == target:
        raise DatabaseOperationError("A distinct existing backup database is required.")
    if not check_database(source, required_tables, required_migrations)["ok"]:
        raise DatabaseOperationError("Backup failed integrity or schema validation; restore was stopped.")
    if target.exists() and not confirm_overwrite:
        raise DatabaseOperationError("Restore destination exists; explicit overwrite confirmation is required.")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".restore-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        temporary.unlink()
        _copy_validated(source, temporary)
        if not check_database(temporary, required_tables, required_migrations)["ok"]:
            raise DatabaseOperationError("Restored database failed validation; original destination was preserved.")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target

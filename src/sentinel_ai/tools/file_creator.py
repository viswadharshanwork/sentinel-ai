"""Create new UTF-8 text files inside Sentinel AI's dedicated workspace."""

from pathlib import Path
import os
import tempfile

from sentinel_ai.tools.file_reader import DEFAULT_WORKSPACE, resolve_workspace_root


class FileCreatorError(ValueError):
    """Raised when a filename is invalid or the target already exists."""


def verify_created_text(filename: str, expected_content: str, workspace: Path | None = None) -> bool:
    """Verify the postcondition of a planned file creation inside the workspace."""
    root = resolve_workspace_root(workspace)
    if not isinstance(filename, str) or not filename or Path(filename).name != filename or any(char in filename for char in ("/", "\\", ":", "\0")):
        return False
    target = (root / filename).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return False
    if not target.is_file():
        return False
    try:
        return target.read_text(encoding="utf-8") == expected_content
    except (OSError, UnicodeDecodeError):
        return False


def create_text_file(filename: str, content: str, workspace: Path | None = None) -> str:
    """Create a new text file without overwriting an existing workspace file."""
    if not isinstance(filename, str) or not filename.strip():
        raise FileCreatorError("Provide a filename for the new text file.")
    if not isinstance(content, str):
        raise FileCreatorError("File content must be text.")
    if filename in (".", "..") or Path(filename).name != filename or any(
        char in filename for char in ("/", "\\", ":", "\0")
    ):
        raise FileCreatorError("Use a simple filename without directories or path separators.")
    if filename.startswith("."):
        raise FileCreatorError("Hidden filenames are not allowed.")
    root = resolve_workspace_root(workspace)
    root.mkdir(parents=True, exist_ok=True)
    target = (root / filename).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise FileCreatorError("The requested path is outside the Sentinel workspace.") from None
    temporary_name = None
    try:
        fd, temporary_name = tempfile.mkstemp(prefix=".sentinel-incomplete-", suffix=".tmp", dir=root)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard-link publishes a complete file atomically and fails if target exists.
        # Some Windows filesystems deny hard links; fall back to exclusive creation,
        # which still prevents overwrites and removes partial data after write errors.
        try:
            os.link(temporary_name, target)
        except OSError as link_error:
            if isinstance(link_error, FileExistsError):
                raise
            try:
                with target.open("x", encoding="utf-8", newline="") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                raise
            except OSError:
                target.unlink(missing_ok=True)
                raise
    except FileExistsError:
        raise FileCreatorError("That workspace file already exists; it was not overwritten.") from None
    except OSError as exc:
        raise FileCreatorError(f"Workspace file creation failed safely ({type(exc).__name__}).") from None
    finally:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
    return filename

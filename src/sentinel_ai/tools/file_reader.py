"""Read UTF-8 text files from Sentinel AI's dedicated workspace only."""

from pathlib import Path
import os
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env", override=False)
DEFAULT_WORKSPACE = Path(os.getenv("SENTINEL_WORKSPACE", str(_PROJECT_ROOT / "sentinel_workspace"))).expanduser()
if not DEFAULT_WORKSPACE.is_absolute():
    DEFAULT_WORKSPACE = _PROJECT_ROOT / DEFAULT_WORKSPACE
MAX_TEXT_FILE_BYTES = 1_000_000


class FileReaderError(ValueError):
    """Raised for missing, unsafe, or unsupported workspace files."""


def resolve_workspace_root(workspace: Path | None = None) -> Path:
    """Resolve a workspace only when its final directory is not a symlink/junction."""
    candidate = workspace or DEFAULT_WORKSPACE
    is_junction = getattr(candidate, "is_junction", lambda: False)()
    if candidate.is_symlink() or is_junction:
        raise FileReaderError("The Sentinel workspace itself cannot be a symlink or junction.")
    return candidate.resolve()


def _resolve_workspace_file(path: str, workspace: Path | None = None) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise FileReaderError("Provide a relative workspace filename.")
    requested = Path(path)
    if requested.is_absolute():
        raise FileReaderError("Absolute paths are not allowed; use a workspace-relative path.")
    root = resolve_workspace_root(workspace)
    target = (root / requested).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise FileReaderError("The requested path is outside the Sentinel workspace.") from None
    return target


def read_text_file(path: str, workspace: Path | None = None) -> str:
    """Read a UTF-8 text file beneath the workspace, rejecting traversal and symlinks out."""
    target = _resolve_workspace_file(path, workspace)
    if not target.is_file():
        raise FileReaderError("The requested workspace file does not exist or is not a file.")
    if target.stat().st_size > MAX_TEXT_FILE_BYTES:
        raise FileReaderError("The requested text file exceeds the 1 MB limit.")
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise FileReaderError("The requested file is not valid UTF-8 text.") from None

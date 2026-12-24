"""Safe tools available to Sentinel AI."""

from sentinel_ai.tools.calculator import CalculatorError, calculate
from sentinel_ai.tools.email_drafter import draft_email
from sentinel_ai.tools.file_creator import FileCreatorError, create_text_file
from sentinel_ai.tools.file_reader import FileReaderError, read_text_file
from sentinel_ai.tools.web_search import search_web

__all__ = [
    "CalculatorError",
    "FileCreatorError",
    "FileReaderError",
    "calculate",
    "create_text_file",
    "draft_email",
    "read_text_file",
    "search_web",
]

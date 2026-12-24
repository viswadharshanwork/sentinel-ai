from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from sentinel_ai.tools import calculator, email_drafter, file_creator, file_reader, web_search


class CalculatorToolTests(unittest.TestCase):
    def test_calculates_arithmetic(self) -> None:
        self.assertEqual(calculator.calculate("(19 * 23) + 1"), 438)

    def test_rejects_non_arithmetic_input(self) -> None:
        with self.assertRaises(calculator.CalculatorError):
            calculator.calculate("__import__('os')")


class FileReaderToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name) / "workspace"
        self.workspace.mkdir()
        (self.workspace / "notes.txt").write_text("Sentinel notes", encoding="utf-8")

    def test_reads_utf8_text_inside_workspace(self) -> None:
        self.assertEqual(file_reader.read_text_file("notes.txt", self.workspace), "Sentinel notes")

    def test_rejects_parent_traversal_and_absolute_paths(self) -> None:
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        for path in ("../outside.txt", str(outside)):
            with self.subTest(path=path), self.assertRaises(file_reader.FileReaderError):
                file_reader.read_text_file(path, self.workspace)

    def test_rejects_symlink_outside_workspace(self) -> None:
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        link = self.workspace / "linked.txt"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is not available on this platform.")
        with self.assertRaises(file_reader.FileReaderError):
            file_reader.read_text_file("linked.txt", self.workspace)


class FileCreatorToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name) / "workspace"

    def test_creates_text_file_inside_workspace(self) -> None:
        filename = file_creator.create_text_file("draft.txt", "Hello", self.workspace)
        self.assertEqual(filename, "draft.txt")
        self.assertEqual((self.workspace / filename).read_text(encoding="utf-8"), "Hello")

    def test_rejects_path_filename_and_preserves_existing_file(self) -> None:
        with self.assertRaises(file_creator.FileCreatorError):
            file_creator.create_text_file("../outside.txt", "no", self.workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        existing = self.workspace / "draft.txt"
        existing.write_text("keep", encoding="utf-8")
        with self.assertRaises(file_creator.FileCreatorError):
            file_creator.create_text_file("draft.txt", "replace", self.workspace)
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")


class WebSearchToolTests(unittest.TestCase):
    def test_missing_optional_key_returns_unavailable_result(self) -> None:
        with patch.object(web_search, "load_dotenv") as load_dotenv, patch.dict(
            os.environ, {}, clear=True
        ):
            result = web_search.search_web("Sentinel AI")
        load_dotenv.assert_called_once_with(Path(web_search.__file__).resolve().parents[3] / ".env")
        self.assertFalse(result["available"])
        self.assertIn("not configured", result["message"])

    def test_search_posts_langsearch_schema_and_parses_webpage_text(self) -> None:
        payload = {
            "code": "200",
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "Result",
                            "url": "https://example.test",
                            "text": "Full webpage text",
                            "datePublished": "2026-01-02",
                        }
                    ]
                }
            },
        }

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(payload).encode("utf-8")

        seen = {}

        def fake_urlopen(request, timeout):
            seen["request"] = request
            seen["timeout"] = timeout
            return Response()

        with patch.object(web_search, "urlopen", fake_urlopen), patch.dict(
            os.environ, {"LANGSEARCH_API_KEY": "mock-secret"}, clear=True
        ), patch.object(web_search, "load_dotenv"):
            result = web_search.search_web("  What is LangSearch?  ")

        self.assertTrue(result["available"])
        self.assertEqual(result["results"][0]["title"], "Result")
        self.assertEqual(result["results"][0]["snippet"], "Full webpage text")
        self.assertEqual(result["results"][0]["date_published"], "2026-01-02")
        self.assertEqual(seen["request"].full_url, web_search.SEARCH_ENDPOINT)
        self.assertEqual(seen["request"].get_method(), "POST")
        self.assertEqual(seen["request"].get_header("Authorization"), "Bearer mock-secret")
        body = json.loads(seen["request"].data.decode("utf-8"))
        self.assertEqual(body["query"], "What is LangSearch?")
        self.assertEqual(body["count"], 5)
        self.assertEqual(body["contents"], {"text": True})
        self.assertEqual(seen["timeout"], web_search.SEARCH_TIMEOUT_SECONDS)

    def test_http_api_failure_returns_unavailable_result(self) -> None:
        error = HTTPError(web_search.SEARCH_ENDPOINT, 503, "Unavailable", {}, None)
        with patch.object(web_search, "urlopen", side_effect=error):
            result = web_search.search_web("Sentinel AI", api_key="mock-secret")
        self.assertFalse(result["available"])
        self.assertIn("HTTP 503", result["message"])

    def test_timeout_returns_unavailable_result(self) -> None:
        with patch.object(web_search, "urlopen", side_effect=TimeoutError):
            result = web_search.search_web("Sentinel AI", api_key="mock-secret")
        self.assertFalse(result["available"])
        self.assertIn("timed out", result["message"])

    def test_empty_results_are_successful_empty_search(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"code":"200","data":{"webPages":{"value":[]}}}'

        with patch.object(web_search, "urlopen", return_value=Response()):
            result = web_search.search_web("No matching documents", api_key="mock-secret")
        self.assertTrue(result["available"])
        self.assertEqual(result["results"], [])
        self.assertIn("no results", result["message"])

    def test_invalid_response_shape_is_handled(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b"not-json"

        with patch.object(web_search, "urlopen", return_value=Response()):
            result = web_search.search_web("Sentinel AI", api_key="mock-secret")
        self.assertFalse(result["available"])
        self.assertIn("invalid JSON", result["message"])


class EmailDrafterToolTests(unittest.TestCase):
    def test_generates_draft_without_sending(self) -> None:
        with patch.object(
            email_drafter,
            "invoke_gemini",
            return_value=SimpleNamespace(content="Subject: Project update\nHello team,"),
        ) as invoke:
            result = email_drafter.draft_email("Share a short project update")
        self.assertEqual(result, {"subject": "Project update", "body": "Hello team,"})
        invoke.assert_called_once()
        self.assertIn("Do not send it", invoke.call_args.args[0])

    def test_rejects_empty_draft_instructions(self) -> None:
        with self.assertRaises(ValueError):
            email_drafter.draft_email(" ")


if __name__ == "__main__":
    unittest.main()

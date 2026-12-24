from __future__ import annotations

import unittest
from contextlib import ExitStack
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sentinel_ai import agent
from sentinel_ai.tools import calculator
from sentinel_ai.tools import file_creator
from sentinel_ai.tools import web_search


class AgentWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.memory_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.memory_temp.cleanup)
        from sentinel_ai.memory.memory_manager import MemoryManager
        from sentinel_ai.memory.memory_store import MemoryStore
        manager = MemoryManager(MemoryStore(Path(self.memory_temp.name) / "sentinel_memory.sqlite3", workspace=self.memory_temp.name))
        self.stack.enter_context(patch.object(agent, "get_memory_manager", return_value=manager))

    def mock_gemini(self, *responses: str) -> None:
        iterator = iter(responses)
        self.prompts: list[str] = []

        def respond(prompt: str):
            self.prompts.append(prompt)
            return SimpleNamespace(content=next(iterator))

        self.stack.enter_context(
            patch.object(agent, "invoke_gemini", respond)
        )

    def test_direct_conversational_request(self) -> None:
        self.mock_gemini(
            "The user asks for a greeting.",
            '{"needs_tool": false, "tool": "none", "expression": "", "plan": "Reply directly."}',
            "Hello! How can I help?",
        )
        calculator_spy = self.stack.enter_context(
            patch.object(agent, "calculate", wraps=calculator.calculate)
        )
        search_spy = self.stack.enter_context(patch.object(agent, "search_web"))

        result = agent.run_agent("Say hello")

        self.assertEqual(result["response"], "Hello! How can I help?")
        self.assertFalse(result["needs_tool"])
        self.assertEqual(result.get("tool_result", ""), "")
        calculator_spy.assert_not_called()
        search_spy.assert_not_called()

    def test_calculator_function_is_called_for_math_and_result_is_used_in_final_response(self) -> None:
        self.mock_gemini(
            "The user asks to multiply 19 by 23.",
            '{"tool": "calculator", "arguments": {"expression": "19 * 23"}, "plan": "Multiply the numbers."}',
        )
        calculator_spy = self.stack.enter_context(
            patch.object(agent, "calculate", wraps=calculator.calculate)
        )

        result = agent.run_agent("What is 19 * 23?")

        self.assertEqual(result["tool_result"]["data"], 437)
        self.assertTrue(result["tool_result"]["success"])
        self.assertEqual(result["response"], "The result is **437**.")
        self.assertEqual(result["selected_tool"], "calculator")
        calculator_spy.assert_called_once_with("19 * 23")
        self.assertEqual(len(self.prompts), 2)

    def test_invalid_calculator_input_is_reported_to_response_generator(self) -> None:
        self.mock_gemini(
            "The user asks to calculate an expression.",
            '{"tool": "calculator", "arguments": {"expression": "__import__(\'os\')"}, "plan": "Calculate it."}',
            "I couldn't calculate that expression. Please provide basic arithmetic.",
        )

        result = agent.run_agent("Calculate __import__('os')")

        self.assertIn("only", result["tool_result"]["error"])
        self.assertIsNone(result["tool_result"]["data"])
        self.assertIn("Please provide", result["response"])

    def test_calculator_execution_error_is_captured(self) -> None:
        self.mock_gemini(
            "The user asks for a calculation.",
            '{"tool": "calculator", "arguments": {"expression": "2 + 2"}, "plan": "Add the values."}',
            "The calculator encountered an internal error.",
        )
        self.stack.enter_context(
            patch.object(agent, "calculate", side_effect=RuntimeError("calculator unavailable"))
        )

        result = agent.run_agent("What is 2 + 2?")

        self.assertEqual(result["tool_result"]["error"], "calculator unavailable")
        self.assertIn("internal error", result["response"])

    def test_file_creator_integration_physically_creates_requested_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "sentinel_workspace"
            self.mock_gemini(
                "The user wants a text file created.",
                'Tool selection:\n```json\n{"needs_tool": true, "tool": "file_creator", '
                '"filename": "hello.txt", "content": "Hello from Sentinel AI.", '
                '"plan": "Create the requested text file."}\n```',
                "Created hello.txt in the workspace.",
            )

            def create_in_test_workspace(filename: str, content: str) -> str:
                return file_creator.create_text_file(filename, content, workspace=workspace)

            with patch.object(agent, "create_text_file", side_effect=create_in_test_workspace) as create_spy:
                self.stack.enter_context(patch("builtins.input", return_value="1"))
                result = agent.run_agent(
                    "Create a text file named hello.txt in my workspace containing Hello from Sentinel AI."
                )

            created_file = workspace / "hello.txt"
            self.assertTrue(created_file.is_file())
            self.assertEqual(created_file.read_text(encoding="utf-8"), "Hello from Sentinel AI.")
            create_spy.assert_called_once_with("hello.txt", "Hello from Sentinel AI.")
            self.assertEqual(result["tool_result"]["tool"], "file_creator")
            self.assertTrue(result["tool_result"]["success"])
            self.assertIn('"success": true', self.prompts[-1])

    def test_regression_file_creator_json_cannot_route_to_direct_response(self) -> None:
        self.mock_gemini(
            "The user requests a file creation.",
            '{"tool_name": "file_creator", "tool_arguments": '
            '{"filename": "regression.txt", "content": "created"}, "plan": "Create a file."}',
            "The file was created.",
        )
        create_spy = self.stack.enter_context(
            patch.object(agent, "create_text_file", return_value="regression.txt")
        )
        self.stack.enter_context(patch("builtins.input", return_value="1"))

        result = agent.run_agent("Create regression.txt")

        create_spy.assert_called_once_with("regression.txt", "created")
        self.assertEqual(result["selected_tool"], "file_creator")
        self.assertEqual(result["tool_result"]["tool"], "file_creator")

    def test_search_response_preserves_api_urls_and_formats_source_results(self) -> None:
        urls = [f"https://source.example/article-{index}?ref=api" for index in range(1, 6)]
        search_result = {
            "tool": "web_search",
            "success": True,
            "error": "",
            "data": {
                "available": True,
                "query": "Sentinel AI",
                "results": [
                    {
                        "title": f"Source {index}",
                        "url": url,
                        "snippet": f"Source {index} reports a distinct finding. More details follow.",
                        "text": "",
                        "date_published": "2026-05-14" if index == 1 else None,
                    }
                    for index, url in enumerate(urls, start=1)
                ],
                "message": "",
            },
        }

        response = agent.generate_response({"request": "Search for Sentinel AI", "tool_result": search_result})
        text = response["response"]

        self.assertIn("Search results (5)", text)
        self.assertEqual(text.count("Source:"), 5)
        for index, url in enumerate(urls, start=1):
            self.assertIn(f"[Source {index}](<{url}>)", text)
        self.assertIn("Publication date: 2026-05-14", text)

    def test_search_response_keeps_five_results_without_repeating_paragraphs(self) -> None:
        repeated_snippet = "The same API-provided text appears for each result."
        result = {
            "tool": "web_search",
            "success": True,
            "error": "",
            "data": {
                "results": [
                    {
                        "title": f"Article {index}",
                        "url": f"https://source.example/{index}",
                        "snippet": repeated_snippet,
                        "date_published": None,
                    }
                    for index in range(1, 6)
                ]
            },
        }

        response = agent.generate_response({"request": "Search", "tool_result": result})["response"]
        summary_lines = [line for line in response.splitlines() if line.startswith("Summary:")]

        self.assertEqual(response.count("\n1.") + response.count("\n2.") + response.count("\n3.") + response.count("\n4.") + response.count("\n5."), 5)
        self.assertEqual(response.count("Search results (5)"), 1)
        self.assertEqual(len(summary_lines), 5)
        self.assertEqual(len(set(summary_lines)), 5)
        self.assertEqual(response.count(repeated_snippet), 1)

    def test_explicit_web_search_routes_and_extracts_query_and_result_count(self) -> None:
        self.mock_gemini("The user wants current search results.")
        results = [
            {
                "title": f"Result {index}",
                "url": f"https://actual.example/{index}",
                "snippet": f"Current source excerpt {index}.",
                "text": "",
                "date_published": None,
            }
            for index in range(1, 6)
        ]
        search_spy = self.stack.enter_context(
            patch.object(
                agent,
                "search_web",
                return_value={"available": True, "query": "latest developments in agents", "results": results, "message": ""},
            )
        )

        result = agent.run_agent(
            "Search the web for the latest developments in autonomous AI agents. "
            "Give me five useful results with their source links."
        )

        search_spy.assert_called_once_with("the latest developments in autonomous AI agents", count=5)
        self.assertEqual(result["selected_tool"], "web_search")
        self.assertEqual(result["tool_result"]["tool"], "web_search")
        self.assertEqual(result["response"].count("Source:"), 5)
        self.assertIn("https://actual.example/5", result["response"])
        self.assertEqual(len(self.prompts), 1)

    def test_latest_information_request_routes_to_web_search(self) -> None:
        self.mock_gemini("The user wants recent information.")
        search_spy = self.stack.enter_context(
            patch.object(
                agent,
                "search_web",
                return_value={"available": True, "query": "latest quantum computing news", "results": [], "message": ""},
            )
        )

        result = agent.run_agent("Find the latest developments in quantum computing")

        search_spy.assert_called_once_with("developments in quantum computing", count=5)
        self.assertEqual(result["selected_tool"], "web_search")
        self.assertEqual(result["response"], "LangSearch returned no results.")

    def test_missing_search_key_returns_honest_error_without_gemini_fabrication(self) -> None:
        self.mock_gemini("The user requests an online search.")
        self.stack.enter_context(patch.object(web_search, "_search_key", return_value=None))
        search_spy = self.stack.enter_context(
            patch.object(agent, "search_web", wraps=web_search.search_web)
        )

        result = agent.run_agent("Look up current information about LangGraph")

        search_spy.assert_called_once_with("current information about LangGraph", count=5)
        self.assertFalse(result["tool_result"]["success"])
        self.assertIn("LANGSEARCH_API_KEY is not configured", result["response"])
        self.assertEqual(len(self.prompts), 1)

    def test_search_api_failure_returns_honest_error_without_gemini_fabrication(self) -> None:
        from urllib.error import HTTPError

        self.mock_gemini("The user requests web research.")
        self.stack.enter_context(patch.object(web_search, "_search_key", return_value="test-key"))
        self.stack.enter_context(
            patch.object(
                web_search,
                "urlopen",
                side_effect=HTTPError(web_search.SEARCH_ENDPOINT, 503, "Unavailable", {}, None),
            )
        )

        result = agent.run_agent("Research current information about LangGraph")

        self.assertEqual(result["selected_tool"], "web_search")
        self.assertFalse(result["tool_result"]["success"])
        self.assertIn("LangSearch returned HTTP 503", result["response"])
        self.assertEqual(len(self.prompts), 1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import os
import unittest
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from sentinel_ai import llm_config


@dataclass
class FakeResponse:
    content: str


class ProviderError(Exception):
    def __init__(self, status: int, provider_code: str):
        super().__init__(f"HTTP {status}: {provider_code}")
        self.status_code = status
        self.provider_code = provider_code

    def code(self) -> int:
        return self.status_code


class FakeModel:
    def __init__(self, name: str, outcomes: list[Any]):
        self.name = name
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def invoke(self, prompt: str, *, timeout: float) -> FakeResponse:
        self.calls.append({"prompt": prompt, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class InvokeGeminiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "GEMINI_MODEL": "test-primary",
                    "GEMINI_FALLBACK_MODEL": "test-fallback",
                    "GOOGLE_API_KEY": "mock-key",
                },
            )
        )
        self.stack.enter_context(patch.object(llm_config, "MAX_ATTEMPTS", 2))
        self.stack.enter_context(patch.object(llm_config, "MAX_REQUEST_SECONDS", 120.0))
        self.stack.enter_context(patch.object(llm_config, "ATTEMPT_TIMEOUT_SECONDS", 30.0))
        self.stack.enter_context(patch.object(llm_config.time, "sleep", lambda _delay: None))
        self.stack.enter_context(patch.object(llm_config.random, "uniform", lambda low, _high: low))

    def install_models(self, primary: FakeModel, fallback: FakeModel) -> None:
        models = {"test-primary": primary, "test-fallback": fallback}
        self.stack.enter_context(patch.object(llm_config, "create_gemini_model", lambda name: models[name]))

    def test_primary_success(self) -> None:
        primary = FakeModel("test-primary", [FakeResponse("primary response")])
        fallback = FakeModel("test-fallback", [])
        self.install_models(primary, fallback)

        response = llm_config.invoke_gemini("hello")

        self.assertEqual(response.content, "primary response")
        self.assertEqual(len(primary.calls), 1)
        self.assertEqual(primary.calls[0]["timeout"], 30.0)
        self.assertEqual(fallback.calls, [])

    def test_503_retries_primary_then_fallback_succeeds(self) -> None:
        self._assert_transient_retries_then_fallback(503, "UNAVAILABLE")

    def test_504_retries_primary_then_fallback_succeeds(self) -> None:
        self._assert_transient_retries_then_fallback(504, "DEADLINE_EXCEEDED")

    def _assert_transient_retries_then_fallback(self, status: int, provider_code: str) -> None:
        primary = FakeModel(
            "test-primary",
            [ProviderError(status, provider_code), ProviderError(status, provider_code)],
        )
        fallback = FakeModel("test-fallback", [FakeResponse("fallback response")])
        self.install_models(primary, fallback)

        response = llm_config.invoke_gemini("hello")

        self.assertEqual(response.content, "fallback response")
        self.assertEqual(len(primary.calls), 2)
        self.assertEqual(len(fallback.calls), 1)
        self.assertEqual(fallback.calls[0]["timeout"], 30.0)

    def test_both_models_failing_reports_both_statuses(self) -> None:
        primary = FakeModel("test-primary", [ProviderError(503, "UNAVAILABLE")] * 2)
        fallback = FakeModel("test-fallback", [ProviderError(504, "DEADLINE_EXCEEDED")] * 2)
        self.install_models(primary, fallback)

        with self.assertRaisesRegex(RuntimeError, r"HTTP 503 and 504"):
            llm_config.invoke_gemini("hello")

        self.assertEqual(len(primary.calls), 2)
        self.assertEqual(len(fallback.calls), 2)

    def test_authentication_error_is_not_retried(self) -> None:
        primary = FakeModel("test-primary", [ProviderError(401, "UNAUTHENTICATED")])
        fallback = FakeModel("test-fallback", [])
        self.install_models(primary, fallback)

        with self.assertRaises(llm_config.ModelProviderError) as raised:
            llm_config.invoke_gemini("hello")

        self.assertEqual(raised.exception.status_code, 401)
        self.assertEqual(len(primary.calls), 1)
        self.assertEqual(fallback.calls, [])

    def test_invoke_gemini_compatibility_wrapper_selects_configured_openai_primary(self) -> None:
        primary = FakeModel("test-openai", [FakeResponse("OpenAI response")])
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "openai", "OPENAI_MODEL": "test-openai", "OPENAI_API_KEY": "mock-openai"}):
            with patch.object(llm_config.model_providers, "create_model", return_value=primary) as factory:
                response = llm_config.invoke_gemini("hello")
        self.assertEqual(response.content, "OpenAI response")
        factory.assert_called_once_with("openai", "test-openai", 30.0)
        self.assertEqual(len(primary.calls), 1)

    def test_openai_503_retries_then_uses_legacy_gemini_fallback(self) -> None:
        primary = FakeModel("openai-primary", [ProviderError(503, "UNAVAILABLE"), ProviderError(503, "UNAVAILABLE")])
        fallback = FakeModel("test-fallback", [FakeResponse("Gemini fallback")])
        self.install_models(primary, fallback)
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "openai", "OPENAI_MODEL": "openai-primary", "OPENAI_API_KEY": "mock-openai"}):
            with patch.object(llm_config.model_providers, "create_model", return_value=primary):
                result = llm_config.invoke_gemini("same prompt")
        self.assertEqual(result.content, "Gemini fallback")
        self.assertEqual(len(primary.calls), 2)
        self.assertEqual(len(fallback.calls), 1)

    def test_openai_authentication_failure_is_sanitized_and_not_retried(self) -> None:
        primary = FakeModel("openai-primary", [ProviderError(401, "invalid_api_key:sk-secret")])
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "openai", "OPENAI_MODEL": "openai-primary", "OPENAI_API_KEY": "mock-openai"}):
            with patch.object(llm_config.model_providers, "create_model", return_value=primary):
                with self.assertRaises(llm_config.ModelProviderError) as raised:
                    llm_config.invoke_model("hello")
        self.assertEqual(raised.exception.category, "authentication")
        self.assertEqual(raised.exception.status_code, 401)
        self.assertNotIn("sk-secret", str(raised.exception))
        self.assertEqual(len(primary.calls), 1)

    def test_configured_fallback_can_use_openai_after_gemini_transient_failures(self) -> None:
        primary = FakeModel("test-primary", [ProviderError(504, "DEADLINE_EXCEEDED")] * 2)
        fallback = FakeModel("openai-fallback", [FakeResponse("OpenAI fallback")])
        self.install_models(primary, FakeModel("unused-gemini-fallback", []))
        with patch.dict(os.environ, {
            "SENTINEL_MODEL_PROVIDER": "gemini",
            "SENTINEL_FALLBACK_PROVIDER": "openai",
            "SENTINEL_FALLBACK_MODEL": "openai-fallback",
            "OPENAI_API_KEY": "mock-openai",
        }):
            with patch.object(llm_config.model_providers, "create_model", return_value=fallback):
                result = llm_config.invoke_model("hello")
        self.assertEqual(result.content, "OpenAI fallback")
        self.assertEqual(len(primary.calls), 2)
        self.assertEqual(len(fallback.calls), 1)


if __name__ == "__main__":
    unittest.main()

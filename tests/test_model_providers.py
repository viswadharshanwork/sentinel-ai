from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sentinel_ai.config import ConfigurationError, load_settings
from sentinel_ai import agent, model_providers


class ModelProviderTests(unittest.TestCase):
    def test_default_configuration_keeps_gemini_and_legacy_models(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = load_settings(load_env=False)
        self.assertEqual(settings.model_provider, "gemini")
        self.assertEqual(settings.model, "gemini-3.8-flash")
        self.assertEqual(settings.fallback_provider, "gemini")
        self.assertEqual(settings.fallback_model, "gemini-3.5-flash-lite")

    def test_openai_configuration_does_not_require_live_credentials(self):
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "openai", "OPENAI_MODEL": "test-model"}, clear=True):
            settings = load_settings(load_env=False)
        self.assertEqual(settings.model_provider, "openai")
        self.assertEqual(settings.openai_model, "test-model")
        self.assertFalse(settings.model_api_key_configured)

    def test_provider_names_are_validated(self):
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "unknown"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "SENTINEL_MODEL_PROVIDER"):
                load_settings(load_env=False)

    def test_openai_model_is_required_only_when_openai_is_selected(self):
        with patch.dict(os.environ, {"SENTINEL_MODEL_PROVIDER": "openai"}, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "OPENAI_MODEL"):
                load_settings(load_env=False)

    def test_openai_factory_keeps_langchain_message_shape_and_explicit_timeout(self):
        captured = {}
        response = SimpleNamespace(content='{"tool":"none","arguments":{}}')

        class FakeChatOpenAI:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def invoke(self, prompt):
                captured["prompt"] = prompt
                return response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-key"}, clear=True):
            with patch.object(model_providers, "_openai_class", return_value=FakeChatOpenAI):
                model = model_providers.create_model("openai", "test-model", 4.25)
                result = model.invoke("structured request", timeout=3.5)

        self.assertIs(result, response)
        self.assertEqual(captured["model"], "test-model")
        self.assertEqual(captured["timeout"], 3.5)
        self.assertEqual(captured["max_retries"], 0)
        self.assertEqual(captured["prompt"], "structured request")
        self.assertEqual(captured["api_key"], "unit-test-key")

    def test_missing_openai_key_is_safe_and_does_not_construct_client(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(model_providers, "_openai_class") as constructor:
                with self.assertRaisesRegex(model_providers.MissingProviderKeyError, "OPENAI_API_KEY"):
                    model_providers.create_model("openai", "test-model", 5)
        constructor.assert_not_called()

    def test_openai_errors_are_normalized_without_raw_provider_message(self):
        error = SimpleNamespace(status_code=401, code="invalid_api_key", message="sk-sensitive-value")
        normalized = model_providers.normalize_provider_error("openai", error)
        self.assertEqual(normalized.provider, "openai")
        self.assertEqual(normalized.status_code, 401)
        self.assertEqual(normalized.provider_code, "invalid_api_key")
        self.assertNotIn("sk-sensitive-value", str(normalized))
        self.assertIn("HTTP 401", str(normalized))

    def test_timeout_and_network_errors_are_categorized_without_exception_text(self):
        timeout = model_providers.normalize_provider_error("openai", TimeoutError("secret timeout details"))
        network = model_providers.normalize_provider_error("openai", ConnectionError("secret host details"))
        self.assertEqual(timeout.category, "timeout")
        self.assertEqual(network.category, "network")
        self.assertNotIn("secret", str(timeout))
        self.assertNotIn("secret", str(network))

    def test_openai_message_content_flows_through_existing_planner_json_validation(self):
        message = SimpleNamespace(content='{"tool":"calculator","arguments":{"expression":"2 + 2"},"plan":"Calculate the expression","confidence":0.99}')

        class FakeChatOpenAI:
            def __init__(self, **_kwargs):
                pass

            def invoke(self, _prompt):
                return message

        with patch.dict(os.environ, {
            "SENTINEL_MODEL_PROVIDER": "openai",
            "OPENAI_MODEL": "test-model",
            "OPENAI_API_KEY": "unit-test-key",
        }, clear=True):
            with patch.object(model_providers, "_openai_class", return_value=FakeChatOpenAI):
                plan = agent.plan_task({"request": "Please work out two plus two"})

        self.assertEqual(plan["selected_tool"], "calculator")
        self.assertEqual(plan["tool_arguments"], {"expression": "2 + 2"})
        self.assertEqual(plan["selection_confidence"]["band"], "HIGH")


if __name__ == "__main__":
    unittest.main()

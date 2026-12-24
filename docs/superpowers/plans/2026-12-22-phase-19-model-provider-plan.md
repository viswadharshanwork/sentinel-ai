# Phase 19 Multi-Provider Model Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to carry out these tasks in order. Steps use checkbox syntax for tracking.

**Goal:** Add a small provider-neutral model facade with Gemini default and an OpenAI proof of concept without changing LangGraph behavior.

**Architecture:** Add a two-provider factory that returns compatible LangChain chat models and sanitized normalized errors. Keep retry, timeout, fallback, and existing call-site compatibility in `llm_config.py`; keep `invoke_gemini` as a delegate.

**Tech Stack:** Python 3.11+, LangGraph, `langchain-google-genai`, `langchain-openai`, python-dotenv, unittest mocks.

**Spec:** `docs/superpowers/specs/2026-12-22-phase-19-model-provider-design.md`

## Global Constraints

- Preserve Gemini as the default and retain legacy `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, and `GOOGLE_API_KEY` behavior.
- Keep secrets in the environment/project `.env`; never change `.env`, expose keys, or print provider response bodies.
- Keep LangGraph, prompts, plan parsing, node structure, guardrails, tool execution, and approval flows unchanged.
- Keep provider SDK retries disabled so Sentinel's existing bounded 503/504 retry/backoff/fallback policy remains authoritative.
- No live provider credentials are required for unit tests or startup under default Gemini configuration.
- Implement Phase 19 only.

## Review Focus

- Missing `OPENAI_API_KEY`: provider invocation fails with a safe configuration error, without breaking default Gemini startup.
- Malformed or unsupported provider/model settings: configuration fails with names/ranges only and no secret values.
- OpenAI 401/400/network errors: errors are sanitized and not incorrectly retried or sent to fallback.
- Primary 503/504 exhaustion: fallback receives the same prompt and respects the same overall deadline.
- Existing AIMessage consumers: planner JSON parsing and final response extraction continue to behave unchanged.

---

### Task 1: Configuration and provider construction

**Files:**
- Create: `src/sentinel_ai/model_providers.py`
- Modify: `src/sentinel_ai/config.py`
- Test: `tests/test_model_providers.py`
- Test: `tests/test_production_readiness.py`

**Interfaces:**
- `create_model(provider: str, model_name: str, timeout_seconds: float) -> BaseChatModel`
- `ModelProviderError` exposes provider, safe category, optional HTTP status/provider code, and a sanitized message.
- Settings add validated provider/fallback provider and provider model settings while preserving existing fields and defaults.

- [x] **Step 1: Write failing tests** for default Gemini settings, OpenAI selection/model validation, unknown providers, missing keys at invocation, and safe constructor arguments.
- [x] **Step 2: Run the focused tests** and confirm they fail because the provider factory/settings are absent.
- [x] **Step 3: Implement the provider factory and settings**; pass keys only to server-side LangChain constructors, set provider SDK `max_retries=0`, and normalize errors without raw messages.
- [x] **Step 4: Run provider and configuration tests** and confirm they pass.

### Task 2: Provider-neutral retry and fallback

**Files:**
- Modify: `src/sentinel_ai/llm_config.py`
- Test: `tests/test_llm_config.py`

**Interfaces:**
- `invoke_model(prompt: str) -> Any` selects and invokes configured primary/fallback providers.
- `invoke_gemini(prompt: str) -> Any` remains a backward-compatible wrapper around `invoke_model`.

- [x] **Step 1: Add failing mocked tests** for OpenAI primary success, default Gemini compatibility, sanitized 401/400 failures, OpenAI 503/504 retry and fallback, and mixed-provider fallback.
- [x] **Step 2: Run the focused retry tests** and confirm the new provider-selection cases fail before implementation.
- [x] **Step 3: Generalize the existing retry/fallback helper** to consume the provider factory while retaining attempt limits, jittered exponential backoff, per-attempt timeout, overall deadline, 503/504-only retry rules, and existing fallback conditions.
- [x] **Step 4: Run all LLM configuration tests** and confirm they pass.

### Task 3: Agent compatibility and security regression coverage

**Files:**
- Modify only if needed: `src/sentinel_ai/agent.py`
- Test: `tests/test_model_providers.py`
- Test: existing `tests/test_agent.py`, `tests/test_approval.py`, `tests/test_adversarial_security.py`

**Interfaces:**
- Existing `invoke_gemini` imports at agent call sites remain valid and return the same message contract.

- [x] **Step 1: Add failing mocked compatibility tests** showing planner JSON extraction and final text extraction work with the OpenAI adapter response shape.
- [x] **Step 2: Run the targeted tests** and record the expected failure.
- [x] **Step 3: Make only the smallest compatibility change**, preserving current graph, planner, guardrail, and approval logic.
- [x] **Step 4: Run focused agent, approval, and security tests**.

### Task 4: Dependency, documentation, and full verification

**Files:**
- Modify: `pyproject.toml`
- Modify: `.env.example`
- Modify: `README.md`

- [x] **Step 1: Add the `langchain-openai` dependency** and blank `OPENAI_API_KEY` / `OPENAI_MODEL` examples plus provider/fallback variables to `.env.example` only.
- [x] **Step 2: Document provider configuration and optional live testing**; state that tests use mocks and do not require credentials.
- [x] **Step 3: Run** `python -m unittest discover -s tests -v` **and** `python -m compileall -q src/sentinel_ai tests`.
- [x] **Step 4: Inspect the final changes** for unrelated edits, model-message compatibility, and secret exposure; report exact test totals and any skipped tests.

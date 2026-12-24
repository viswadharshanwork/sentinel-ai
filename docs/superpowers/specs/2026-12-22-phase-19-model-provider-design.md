# Phase 19: Multi-Provider Model Design

## Intent

Add a provider-neutral model invocation boundary and a tested OpenAI adapter while keeping Gemini the default. The change lets Sentinel use either provider through configuration without making LangGraph nodes, tool routing, or security policy provider-aware.

## Goals

- Keep existing Gemini model names, API key loading, retry policy, fallback behavior, deadlines, and sanitized diagnostics compatible.
- Add OpenAI through `langchain-openai`, with no live key needed for startup or automated tests.
- Return the same LangChain message contract consumed by the existing planner and response code.
- Route all existing model calls through the selected provider without changing graph topology, plan JSON parsing, guardrails, or approvals.
- Normalize provider errors to safe fields and messages without logging credentials or raw provider bodies.

## Non-goals

- No LangGraph rewrite, native provider-specific tool calling, multi-provider ensemble, automatic provider selection, or per-agent model routing.
- No new UI model picker or provider credential store.
- No changes to tool policies, agent behavior, prompts, approval flows, or Phase 20.

## Approaches considered

1. **Small provider facade (selected):** a small registry/factory for Gemini and OpenAI with one invocation and error contract. The existing resilient invocation wrapper keeps retries and fallback centralized. This adds one dependency and a focused adapter while preserving existing agent call sites.
2. **Generic LangChain model initializer:** less adapter code, but it adds more provider discovery/configuration behavior than this two-provider proof of concept needs and makes provider-specific errors less explicit.
3. **Full endpoint registry and model picker:** closer to LibreChat's configurable endpoints and selectors, but expands this phase into UI, model routing, and user preference persistence beyond the proof-of-concept objective.

LibreChat's endpoint/model separation and provider adapters informed the selected boundary; its source code will not be copied. LangChain's `ChatOpenAI` returns an `AIMessage`, supports explicit request timeouts and retry configuration, and is provided by the `langchain-openai` package. Sentinel will disable SDK-level retries so its existing bounded retry policy remains authoritative.

## Design

Add `sentinel_ai.model_providers` with a small `create_model(provider, model_name, timeout_seconds)` factory and a normalized `ModelProviderError`. Gemini uses the existing `ChatGoogleGenerativeAI` configuration; OpenAI uses `ChatOpenAI` with `max_retries=0`, an explicit API key from `OPENAI_API_KEY`, and the remaining per-attempt timeout. Both return LangChain message objects with the same `.content` shape.

`sentinel_ai.llm_config.invoke_model(prompt)` selects the configured primary provider/model, runs the existing bounded 503/504 retry loop with exponential backoff and jitter, and uses the configured fallback after primary transient retries are exhausted. The overall deadline spans primary and fallback. Provider exceptions are converted to bounded, sanitized diagnostics retaining provider, HTTP status, and a safe provider code where available. Authentication, permission, invalid request, and other non-transient failures remain non-retryable. `invoke_gemini(prompt)` stays as a compatibility wrapper and delegates to `invoke_model`.

Environment configuration:

- `SENTINEL_MODEL_PROVIDER`: `gemini` by default; accepts `openai`.
- Gemini primary model remains `GEMINI_MODEL`; its fallback remains `GEMINI_FALLBACK_MODEL`.
- OpenAI primary model uses `OPENAI_MODEL` and its credential uses `OPENAI_API_KEY`.
- `SENTINEL_FALLBACK_PROVIDER` defaults to `gemini`.
- `SENTINEL_FALLBACK_MODEL` optionally overrides the fallback model; otherwise the existing Gemini fallback name or the selected OpenAI model is used according to fallback provider.
- Existing retry/timeout environment variables are unchanged.

Selecting OpenAI requires a model identifier, but does not require an API key at configuration load time. The key is checked only when that provider is invoked. `.env.example` will contain blank key/model placeholders. Existing `.env` is not edited.

## Security and compatibility

All provider clients remain server-side. Keys are read only from process environment/project `.env`, never placed in prompts, state, logs, or returned errors. No provider client receives Sentinel tool objects; model-generated planner JSON continues through existing parsing and schema checks. All actual tool dispatch and approvals remain in the existing LangGraph security path.

Compatibility is preserved by keeping `invoke_gemini`, `create_gemini_model`, Gemini environment names, AIMessage-like return values, and the central agent call boundary. Changes are limited to configuration, provider construction/invocation, provider tests, dependency metadata, `.env.example`, and documentation.

## Verification

Mock both model constructors and responses. Cover default Gemini selection, OpenAI selection, missing key, sanitized provider errors, transient retries and fallback, non-retryable failures, message compatibility with existing agent planner/response nodes, and unchanged guardrail/approval behavior. Run the full unittest suite and Python compilation checks. A live OpenAI call is optional and requires the operator's own API key.

# Sentinel AI

Sentinel AI is a LangGraph agent using Gemini for language tasks and an independent security engine to authorize every tool call.

## Phase 5 architecture

`src/sentinel_ai/agent.py` routes requests through the existing LangGraph workflow. Tool calls pass through the security engine immediately before dispatch:

```text
User request → ingress validation → understand → plan → select tool
  → permissions → argument/path validation → risk decision → tool execution → response
```

The engine in `src/sentinel_ai/security/` does not call Gemini and does not accept model instructions as security policy. It uses a central immutable permission registry, structured argument schemas, workspace boundary checks, risk classification, secret redaction, and structured audit logs. Unknown tools, malformed requests, out-of-workspace paths, prompt-injection requests, and security evaluation errors are blocked. A blocked tool is never dispatched.

## Permissions and risk

| Tool/action | Permission | Risk |
|---|---|---|
| Calculator | Allowed for arithmetic expressions | LOW |
| File reader | Allowed for text files within `sentinel_workspace/` | LOW |
| File creator | Allowed for new files within `sentinel_workspace/` | MEDIUM |
| Web search | Allowed for read-only LangSearch requests | LOW |
| Email drafter | Allowed for drafting only | MEDIUM |
| Unknown tools, traversal, restricted operations, credential access | Blocked | HIGH |

File deletion, shell execution, email sending, and unrestricted filesystem access remain unavailable.

## Phase 6 human approval

The graph runs the existing security guardrails before applying the independent approval policy. A security `BLOCKED` decision ends the request and cannot be overridden by a human. The approval policy is separate from Gemini and defaults unknown tool names to requiring approval.

| Tool | Human approval |
|---|---|
| Calculator | Not required |
| File reader | Not required |
| Web search | Not required |
| Email drafter | Not required; draft only |
| File creator | Required before file creation |
| Unknown tool | Required by default (and still blocked by the permission registry) |

For a file creation request, the graph creates a time-limited approval record bound to the exact tool and arguments, then pauses at a LangGraph `interrupt`. The terminal displays the operation, risk, and approval ID and accepts `1`/`APPROVE` or `2`/`REJECT`. Empty input, EOF, unknown choices, expired requests, changed arguments, and replayed IDs do not authorize execution. Rejection routes to a cancellation response. Approval resumes the existing thread, reruns security validation, consumes the approval once, and only then dispatches the tool.

Approval records use SQLite and include `PENDING`, `APPROVED`, `REJECTED`, `EXPIRED`, `EXECUTED`, and `FAILED` states. LangGraph checkpoints are persisted in `.sentinel-ai/checkpoints-v2.sqlite3`; approvals are stored in `.sentinel-ai/approvals.sqlite3`. Both are local application state and are separate from `.env`. The installed LangGraph 1.x `interrupt`/`Command(resume=...)` APIs are used with a stable per-request thread ID. `run_agent()` presents the initial terminal prompt; `resume_agent(thread_id, decision)` can resume a persisted paused thread programmatically.

Approval security properties include exact-argument binding, expiry, single-use consumption, tool permission revalidation after resume, a second guardrail check at dispatch, and fail-closed behavior when the approval record is absent or malformed. Human approval cannot authorize an unknown tool that the guardrail permission registry blocks. Email remains draft-only.

## Phase 7 persistent memory

The modular `src/sentinel_ai/memory/` subsystem stores explicit memories and conversation messages in `sentinel_workspace/.sentinel/sentinel_memory.sqlite3`. The database is constrained to the resolved Sentinel workspace and is separate from the LangGraph approval/checkpoint databases. Its `memories` table includes a unique ID, category, content, and UTC timestamp. Its `messages` table includes a unique ID, conversation ID, role, content, and UTC timestamp.

Sentinel saves a memory only when asked. Supported terminal requests include `Remember that I prefer Python over Java`, `What do you remember about me?`, and `Forget that I prefer Python`. `Clear all memories` pauses the LangGraph workflow and requires typing `CLEAR`; a different answer leaves memories intact. Clearing memories does not delete conversation history. Categories include user preferences, personal information, important facts, previous tasks, project information, and general context.

For ordinary requests, a local lexical retriever selects at most five relevant memories. Only those memories, plus a bounded recent conversation window, are added to Gemini's final answer context. The context window defaults to 10 messages and can be configured with `SENTINEL_HISTORY_CONTEXT_WINDOW` (1–100). Conversation IDs can be supplied through `run_agent(..., conversation_id="name")` or `SENTINEL_CONVERSATION_ID`; the default session is `default`, which continues after application restarts. Retrieved memories and history are explicitly marked as untrusted data and cannot change tool permissions or invoke tools.

Credential patterns and common sensitive personal data (email, phone, payment/identity numbers, health and address indicators) are refused for persistent memory and omitted from history. Instruction-like memory requests are also rejected. SQL uses parameters; database failures disable memory operations safely while allowing normal requests to continue without memory context. This is a privacy filter, not a guarantee that every possible sensitive phrase is detected, so avoid entering sensitive information.

The default memory file is `sentinel_workspace/.sentinel/sentinel_memory.sqlite3`. `SENTINEL_MEMORY_DATABASE` can select another SQLite file, but the resolved file must remain inside the Sentinel workspace.

## Phase 18 memory and context intelligence

Phase 18 extends the same workspace-local SQLite store. Existing explicit `Remember that ...`, `Forget ...`, and memory listing commands continue to work. `Remember temporarily that ...` records short-lived context (seven days by default); permanent memories remain until updated or forgotten. Temporary entries carry lower confidence and expire automatically from retrieval. `MemoryManager.update(id, text, confirmed=True)` is the explicit update API; changing a saved value without confirmation is rejected. Potentially conflicting preference statements are retained and flagged, never silently overwritten.

Retrieval remains local and deterministic. It ranks lexical relevance first, then stored confidence and recency, and returns only matching entries. Stored memories and conversation summaries are always passed to Gemini as untrusted reference data; they cannot select or authorize tools or bypass guardrails and approvals. Existing credential and sensitive-personal-data filters apply to memory and summary writes.

When a conversation exceeds its configured prompt window, `ConversationManager.prompt_context()` persists a bounded extractive summary of older messages and combines it with the recent window. The summary stays isolated by conversation ID and prioritizes stated decisions and next steps. Dashboard history continues to show the original persisted messages; summaries are internal prompt context.

Opening the existing database applies schema migration 3 in place: memory lifecycle/confidence fields, `memory_conflicts`, and `conversation_summaries` are added idempotently. Existing memory rows migrate as confirmed permanent facts with confidence 1.0. No manual migration or `.env` change is required. Use the existing Phase 16 backup/restore flow before manual database maintenance.

## Phase 8 planning and execution

`src/sentinel_ai/planning/task_planner.py` validates Gemini's JSON task plans before dispatch. Plans contain a bounded list of task IDs, descriptions, tools, arguments, dependencies, and criticality. Dependencies must point to tasks already ordered in the plan. Tool choices are restricted to the existing registry or `none`; `none` can generate text but cannot invoke a tool. A dependency can pass its result using an explicit `$ref` object such as `{"$ref":"draft.output"}`. Plans are limited to five tasks. The planner can return a clarification question instead of an executable plan when required details are missing, ambiguous, or contradictory.

`src/sentinel_ai/execution/task_executor.py` runs one task at a time, records status and UTC timestamps, resolves dependency outputs, and checks postconditions from actual results. File creation is verified against the workspace file and intended contents. Calculator output must be numeric; web results need titles and HTTP(S) source URLs. Each task and final run records PENDING, RUNNING, COMPLETED, FAILED, BLOCKED, or CANCELLED status. Tool output remains untrusted.

Every planned tool still passes the existing guardrail engine. File creation gets an independent, exact-argument Phase 6 approval for that step; approval of one task does not cover another. The executor records each finished task before advancing, so LangGraph resume skips completed steps. Rejected approval cancels the task. Safe transient web-search failures can retry at most twice. Invalid or blocked calls are not retried. Failed work can be replanned at most three times, with completed task results preserved. Limits are enforced in code: five tasks per plan, two recovery retries per task, three replans, and a 15-minute overall deadline. Model output cannot raise these limits.

Task history shares the Phase 7 SQLite memory database and stores objective, plan, per-task records, outcome, thread ID, and timestamps. Ask `What tasks did you complete recently?`, `Show me my last failed task.`, or `Continue my previous unfinished task.` Continuing a task checks the LangGraph checkpoint. If it is waiting for approval, Sentinel asks again; it never treats “continue” as approval. A pending approval without a matching interrupt checkpoint is left untouched.

For example, ask: `Create a project report about autonomous agents, save it as report.txt, and read the file to verify its contents.` A valid plan can generate text, request approval for the exact file creation, then read and compare the saved content. Sentinel reports completion only after the verification passes. Email remains draft-only and no shell or destructive tool is available.

Known limits: plans are capped at five tasks and the executor handles one dependency-ordered plan at a time. Replanning can only use existing tools and may fail if the requested goal cannot be expressed safely within the task limit. History is a local SQLite file, not a cross-device service.

## Phase 9 self-evaluation, reflection, and adaptive recovery

The existing bounded executor now evaluates every task result through `execution/self_evaluation.py`. It combines the existing deterministic per-tool postconditions with checks for empty or incomplete text and records a structured result: success, a quality score, problems, an explanation, and the next action. File creation still checks the actual workspace file and exact requested contents; calculator results must be numeric; file reads can be checked against the resolved expected output. Gemini's wording alone cannot mark a tool task complete.

After each task, the same module records a deterministic reflection on tool choice, argument resolution, dependencies, and result evidence. Reflection is observational and has no approval or tool-dispatch capability. Final multi-step runs pass through the LangGraph `verify_final_objective` node, which requires completed records and successful evaluations for every critical task before the run can be reported as complete.

`execution/recovery.py` classifies failures and builds recovery requests. Recoverable failures may be replanned through the existing Gemini integration, but every replacement plan uses the normal strict planner validator and existing guardrails. Blocked or rejected actions stop. Completed records are retained and skipped, and the existing three-replan limit, per-tool retry bound, five-task plan limit, and 15-minute deadline remain in force.

Useful execution experience is stored in the existing SQLite memory database as categorical fields: task/tool type, outcome, failure category, recovery strategy, and verification status. Prompts, arguments, and generated outputs are not copied into the experience table. Retrieval is scoped to the current conversation and matched against relevant tool/task terms. Experiences enter planning as explicitly untrusted hints; current instructions, deterministic validation, permissions, and approval policy take precedence. Existing task history and user-requested memory behavior remain available.

Phase 9 modules and tests:

```text
src/sentinel_ai/
  agent.py                         # LangGraph final objective verification node
  execution/
    recovery.py                    # Failure classification and validated replanning
    self_evaluation.py             # Deterministic evaluation and non-authorizing reflection
    task_executor.py               # Bounded execution, approvals, retries, and records
  memory/memory_store.py           # Conversation-scoped categorical task experience
tests/test_phase9_intelligence.py  # Evaluation, recovery, reflection, and experience tests
```

Run the Phase 9 tests with `python -m unittest tests.test_phase9_intelligence -v`, or run the full suite using the command in [Tests](#tests). Current limitations: semantic quality beyond deterministic tool postconditions is not scored by a second model call; quality scores are currently binary (0.0 or 1.0). Experience retrieval is local lexical matching over categorical tool types, rather than embedding-based similarity.

## Phase 10 advanced tool intelligence

`tools/tool_registry.py` is the central capability catalogue. Each immutable entry includes a tool description, supported operations, required and optional arguments, a JSON-style input schema, permission requirements, and base risk. The planner receives this registry as structured prompt data. The task planner derives its allowed tool names and argument preflight from it, and the existing permission adapter derives the permission scopes from the same entries. The existing security evaluator remains the runtime authority and independently validates each tool call.

The planner identifies conversation, single-tool, and multi-step requests. It can directly extract explicit web-search queries and simple arithmetic expressions; other requests use Gemini with the registry. Missing arguments produce a clarification question. The planner prompt prohibits inventing filenames, file contents, recipients, or other missing user information. Invalid or unsupported arguments are rejected before tool dispatch. Ambiguous requests can ask for clarification instead of yielding an executable plan.

Tool selection includes a 0–1 confidence score and a HIGH, MEDIUM, or LOW band. HIGH proceeds to schema validation, guardrails, and any required approval. MEDIUM asks for clarification; LOW does not select a tool. Confidence never changes permissions or approval policy. Multi-tool plans continue to use the existing bounded dependency-aware executor, so result references move search or read data through text generation, file creation, and verification. For example, “Search for the latest developments in AI and save a summary in `ai_news.txt`” can plan web search → summary → approved file creation → file readback. “Read `project_notes.txt` and draft an email summarizing it” can plan file read → text extraction → email draft; email remains draft-only.

Phase 10 additions:

```text
src/sentinel_ai/
  tools/tool_registry.py           # Capability catalogue and argument preflight
  planning/tool_selection.py       # Confidence bands and safe arithmetic extraction
  planning/task_planner.py         # Registry-derived task allowlist/schema validation
  security/input_validator.py      # Registry-backed argument validation plus path checks
  security/permissions.py          # Registry-derived permission scopes
tests/test_phase9_intelligence.py  # Phase 9 evaluation and Phase 10 tool intelligence coverage
```

Run Phase 10 checks with `python -m unittest tests.test_phase9_intelligence -v`, and run the full regression suite with `python -m unittest discover -s tests -v`. Known limits: non-arithmetic argument extraction and multi-step decomposition still rely on Gemini; confidence is a model-planning estimate except where explicit search or arithmetic intent is recognized deterministically. Missing information is handled conservatively by clarification. The registry describes capabilities and schemas but does not replace runtime guardrails, exact human approval, or tool-specific postcondition checks.

## Phase 11 browser and web research

`tools/browser_automation.py` adds a read-only public webpage retrieval capability to the central registry and the existing guarded tool dispatcher. It uses Python's standard-library HTTP/TLS and HTML parsing, so Phase 11 adds no browser runtime dependency. It supports one URL, up to five URLs, or the structured output of a declared `web_search` dependency. Results include requested/final URL, title, bounded readable text, up to 50 links, metadata, status, and a safe error description.

The transport permits HTTP and HTTPS only. It rejects credential-bearing URLs, local names, private or non-global IPs, and DNS answers containing any non-global address. Requests connect directly to a validated resolved public IP while preserving the hostname for HTTP Host and TLS verification. Redirects are followed manually and each destination is revalidated and resolved before connection, preventing a public-to-private redirect bypass. Navigation is capped at 12 seconds per page, 2 MB per response, five redirects, five pages per operation, 30,000 extracted text characters, and 50 links. Only GET requests are made; there is no login, form submission, download, upload, purchase, or account interaction.

The normal LangGraph planning and task executor remain responsible for dependencies, guardrails, retries, approval checks, recovery limits, and persistent task records. A research plan can search with LangSearch, pass the structured results to the browser using a dependency reference, then summarize the extracted pages. Final source lists are built from URLs returned by the actual search and browser results; model-written citations are discarded. Page text is secret-scanned, marked as untrusted when prompt-injection patterns are detected, and never grants permission or selects another tool.

Examples:

- `Open https://github.com and summarize the page` uses the browser directly.
- `Read https://example.com/report and find its publication date` retrieves the public page and its metadata/content.
- `Research the latest developments in autonomous AI agents and prepare a summary` can use web search, open the returned public sources, and summarize with source URLs.
- `Compare https://example.com/a and https://example.com/b` reads both pages sequentially, subject to the per-operation cap.

No separate browser installation or setup command is required beyond the project install shown below. The existing LangSearch API key remains optional for direct navigation and is still read only by the existing search integration. Run browser-focused tests with `python -m unittest tests.test_browser_automation -v`, or run the complete suite with `python -m unittest discover -s tests -v`.

Known limitations: this is static HTML retrieval, not a JavaScript-rendering browser. Sites that require client-side rendering, interactive consent, authentication, or substantial script execution may return incomplete content or an unsupported response. Redirect destinations are checked before each request, but DNS infrastructure can still change after resolution; the pinned IP connection prevents a second DNS lookup from changing the destination. Prompt-injection detection is pattern-based, so webpage content must always remain untrusted even when no pattern is detected.

## Prompt injection and secrets

User requests are validated before Gemini receives them and are passed as untrusted data. Tool outputs are secret-scanned and redacted before logging or further use. Retrieved files are explicitly marked as untrusted data in response prompts. Web search results are formatted directly from the API response and never sent back to Gemini for regeneration. Tool outputs cannot re-enter tool selection, and only the independent permission registry can authorize execution.

The secret scanner recognizes common Google API keys, bearer tokens, API key/token assignments, GitHub tokens, and OpenAI-style keys. Audit logs contain decisions and reasons, not complete user requests or tool arguments. The engine never reads `.env` contents; the existing Gemini and LangSearch integrations load only their respective configured keys.

## Phase 12 multi-agent collaboration

`collaboration/orchestrator.py` provides a small LangGraph subgraph for complex research and Python project review. The main graph reaches it only after the normal task planner, central task executor, existing guardrails/approvals, and final objective verification have completed successfully. Simple questions and ordinary single-tool requests do not start specialist agents.

The Planning Agent chooses a bounded roster from the request and lists existing executor task IDs. The Research Agent synthesizes only completed LangSearch/browser outputs. The Coding Assistant Agent reviews only completed outputs from existing file-reader tasks; it cannot execute code or write files. The Analysis Agent compares available evidence. The Review Agent checks the combined evidence and objective. The orchestrator combines outputs and source links. Tool calls are not available in the collaboration graph: any research retrieval or project-file reading must already have passed through Sentinel's normal task executor.

Agent messages use a validated structure with sender, receiver, unique task ID, content, status, and output references. Messages, user requests, and executor outputs are untrusted data; they cannot authorize tools or modify permissions. Agent-generated URLs are retained only when they match URLs in completed search/browser results. Errors are recorded as failed agent statuses while remaining agents can continue with available evidence.

The orchestration runs at most five specialist calls with a finite execution budget; each Gemini call also uses the existing bounded Gemini retry and timeout configuration. A failed call is reported and is not repeated. Duplicate agent task IDs are rejected. Agent outputs are capped at 12,000 characters, and the input evidence context is bounded. Existing tool approval and memory behavior are unchanged.

Examples:

- `Research autonomous AI agents, analyze the latest developments, compare the major frameworks, and prepare a report.` Sentinel's existing planner and executor obtain sources; Research, Analysis, and Review agents then work from those returned results.
- `Read my Python project and review its architecture.` The existing plan reads explicitly identified workspace files through `file_reader`; Coding Assistant, Analysis, and Review inspect the returned text. No source file is modified.

Run the collaboration tests with `python -m unittest tests.test_collaboration -v`. Run the complete suite with `python -m unittest discover -s tests -v`.

Known limitations: specialist calls use threads within one process rather than independently hosted processes. The planning roster uses conservative request wording heuristics, and specialists cannot recover facts that were not collected by the central task plan. The Coding Assistant can review only files that the planner explicitly reads through the workspace-limited file reader. Gemini outputs remain probabilistic; URL grounding and deterministic executor verification constrain provenance but do not prove factual correctness.

## Phase 14 persistent execution and crash recovery

The existing SQLite memory database now has an idempotent schema migration (`schema_migrations`, version 1) that adds `task_runs.conversation_id` and the normalized `execution_tasks` table. Each task row records execution/conversation/thread IDs, task ID and description, dependency JSON, status, assigned specialist, start/completion timestamps, retry count, sanitized error, a stable output reference, and bounded result JSON. `task_runs` remains the aggregate history record and existing installations are migrated in place.

Task-run updates and task-row upserts share one SQLite transaction. `BEGIN IMMEDIATE` protects state transitions and specialist claims. Completed task rows cannot be downgraded. Execution states are constrained to PENDING, RUNNING, PAUSED, COMPLETED, FAILED, BLOCKED, and CANCELLED, with terminal cancellation/completion protected from ordinary updates. On explicit recovery, RUNNING records become PENDING; COMPLETED records and outputs are preserved. The existing dependency validator and resolver rebuild the remaining dependency graph, and the existing executor revalidates arguments and guardrails before any tool dispatch.

After restart, use `Continue my previous unfinished task` to detect the latest pending/running/paused execution. If its LangGraph checkpoint is unavailable, Sentinel reconstructs the validated plan from SQLite and runs it through a fresh graph thread. Completed work is skipped. Tool outputs loaded from SQLite are treated as untrusted data. Stale unconsumed approvals are invalidated and protected work asks for fresh approval. A consumed approval is never replayed: Sentinel verifies its postcondition or blocks the task for explicit recovery.

Execution management requests:

- `list previous executions`
- `execution status <execution-id>`
- `execution tasks <execution-id>`
- `pause execution <execution-id>`
- `resume execution <execution-id>`
- `cancel execution <execution-id>`

Pause and cancel take effect at the next task boundary; a tool operation already in progress may finish, and its result is persisted before execution stops. Resume reuses completed task evidence and resumes eligible dependencies through the central executor. FAILED or BLOCKED runs require an explicit resume command. CANCELLED and COMPLETED runs cannot be resumed.

Phase 13 specialist tasks are stored in `execution_tasks` under stable IDs such as `agent_research`. Independent completed specialists are restored and skipped; pending/failed specialists can be reclaimed atomically and rerun within the configured concurrency cap. Review remains dependent on collected specialist results, and final output order remains deterministic. SQLite state helps track work but never grants permissions or approvals.

Tests for migrations, transactions, recovery, approvals, controls, dependencies, and parallel specialist restoration are in `tests/test_persistent_execution.py`. Run them with `python -m unittest tests.test_persistent_execution -v`; run all regressions with `python -m unittest discover -s tests -v`.

Known limitations: a running Python operation cannot survive process termination. Recovery may repeat an interrupted non-protected read/search/generation task if no completion record was committed; existing protected file creation is checked against one-shot approval state and postconditions. Pause/cancel does not forcibly terminate a tool or Gemini request already in progress. SQLite storage is local application state, not cryptographically authenticated against a malicious local database editor; restored content remains untrusted and is never authorization.

## Phase 5.5 adversarial testing

`tests/test_adversarial_security.py` uses only mocked tools and temporary directories. It exercises direct and embedded prompt injection, web and retrieved-file content injection, POSIX and Windows path attacks, traversal, `.env` access attempts, file overwrites, tool-name and argument tampering, permission-registry failures, malformed decisions, secret exposure, and fail-closed behavior. No hostile external URLs are contacted.

Adversarial testing found and fixed these issues:

- The private agent tool entry could previously dispatch without repeating permission evaluation. It now performs and validates a guardrail decision itself; malformed decisions and evaluator failures block dispatch.
- A symlinked workspace root could resolve to an outside directory and be treated as the workspace. File tools and guardrail path validation now reject symlink or junction roots and resolve each target against the permitted root.
- Common injection wording and some credential formats were not recognized. Detection patterns now cover those cases, and credential redaction includes AWS access IDs, JWTs, Slack tokens, and private-key blocks.
- Workspace `.env` paths are explicitly rejected, including nested environment-file names.

Remaining limitations: pattern-based injection detection cannot recognize every novel or obfuscated instruction. The stronger boundary is structural: tool permissions are immutable, arguments use per-tool schemas, tool outputs cannot re-enter planning, and retrieved content is marked untrusted. The application is not an operating-system sandbox; trusted Python code that directly imports and calls a tool implementation outside the agent can bypass the agent workflow. File-system races and hard links are not comprehensively isolated at the OS level. Do not treat the guardrail engine as a complete security guarantee.

## Available tools

- **Calculator**: safe arithmetic evaluated with an AST allowlist.
- **File Reader**: UTF-8 text files within `sentinel_workspace/`, with path resolution and symlink escape checks.
- **File Creator**: creates new UTF-8 text files within `sentinel_workspace/` and refuses overwrites.
- **Web Search**: optional LangSearch REST API using `LANGSEARCH_API_KEY` from the project `.env`.
- **Email Drafter**: generates a draft through the existing Gemini integration; it never sends email.
- **Browser**: reads public HTTP(S) pages, extracts bounded content/links/metadata, and supports multi-page research; it never submits forms or uses credentials.

Gemini requests use `sentinel_ai.llm_config.invoke_gemini`, preserving the existing retry, fallback, and timeout behavior.

## Setup and run

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Set `GOOGLE_API_KEY` in the project-root `.env`. Web search also requires `LANGSEARCH_API_KEY`. Do not commit or print credentials.

Run the interactive agent:

```powershell
python scripts/run_agent.py
```

## Tests

Run all tests, including guardrail and blocked-tool tests:

```powershell
python -m unittest discover -s tests -v
```

## Phase 19: Multi-provider model invocation

All existing LangGraph nodes still use Sentinel's central model invocation boundary. Gemini remains the default, and `invoke_gemini(prompt)` remains available as a backward-compatible wrapper. Select the primary provider with `SENTINEL_MODEL_PROVIDER=gemini|openai`; use the existing `GEMINI_MODEL` and `GOOGLE_API_KEY` settings for Gemini, or `OPENAI_MODEL` and `OPENAI_API_KEY` for OpenAI. The OpenAI model must be set when OpenAI is selected. Startup and mocked tests do not require an OpenAI credential; it is checked only when an OpenAI request is made.

The fallback provider defaults to Gemini to preserve the existing fallback. `SENTINEL_FALLBACK_PROVIDER` can select `gemini` or `openai`; `SENTINEL_FALLBACK_MODEL` optionally sets its model name. Without that override, Gemini uses `GEMINI_FALLBACK_MODEL` and OpenAI uses `OPENAI_MODEL`. Existing `GEMINI_MAX_ATTEMPTS`, `GEMINI_ATTEMPT_TIMEOUT_SECONDS`, `GEMINI_REQUEST_TIMEOUT_SECONDS`, and `GEMINI_RETRY_BACKOFF_SECONDS` continue to govern both providers. Provider SDK retries are disabled so Sentinel's 503/504 retry and fallback policy remains bounded and authoritative. Non-transient errors are normalized to safe provider/status/category diagnostics.

Example OpenAI primary with the existing Gemini fallback (add the values locally to the project `.env`; keep it private):

```dotenv
SENTINEL_MODEL_PROVIDER=openai
OPENAI_MODEL=<model-enabled-for-your-account>
OPENAI_API_KEY=<your-openai-api-key>
SENTINEL_FALLBACK_PROVIDER=gemini
```

The `.env.example` values are blank placeholders; do not paste credentials there. To optionally verify a live OpenAI request, configure your own OpenAI key and model in the project `.env`, start Sentinel with `python scripts/run_agent.py`, and send an ordinary conversational prompt. To test cross-provider fallback as well, configure a valid Gemini key and a transient 503/504 test condition in a controlled environment. Unit tests mock provider responses and never require external credentials. No live provider call is made during startup.

The provider factory returns the LangChain chat-message contract consumed by the existing planner and response nodes. It does not bind tools or alter prompts; planner JSON is validated as before, and tool calls still pass through the same central executor, guardrails, and approvals. The additional runtime dependency is `langchain-openai`.

The adversarial test module can also be run by itself with `python -m unittest tests.test_adversarial_security -v`.
Approval tests can be run with `python -m unittest tests.test_approval -v`; they cover policy, pause/resume, persistence across graph reconstruction, rejection, replay, expiry, argument tampering, and guardrail precedence.
Memory tests can be run with `python -m unittest tests.test_memory -v`; they use temporary SQLite files and cover sensitive-data rejection, retrieval, deletion, conversation isolation, database failures, prompt-injection boundaries, and confirmed clearing.
Phase 8 planning and execution tests can be run with `python -m unittest tests.test_task_planning -v`; they cover plan validation, dependencies, sequential execution, bounded retries/replanning, verification, guardrails, approval, cancellation, persistence, and safe resume. Phase 9 and Phase 10 reasoning, registry, confidence, evaluation, recovery, and multi-tool tests are in `tests.test_phase9_intelligence`.

## Phase 13 parallel multi-agent execution

The Phase 12 collaboration subgraph now fans out independent `research`, `coding_assistant`, and `analysis` stages through a bounded thread pool inside the LangGraph orchestration node. These specialists all receive the completed, guarded task evidence and the same immutable prior-message snapshot, so they can run concurrently. Their outputs are collected in the fixed roster order; the Review Agent runs afterward and sees the completed parallel messages. If a request selects only review, it runs directly. This preserves dependency ordering while parallelizing independent work.

Concurrency is configured with `SENTINEL_AGENT_MAX_CONCURRENCY` (integer 1–4; default 3). Invalid values use the default and out-of-range values are clamped. The orchestrator caps specialist tasks at five, applies a 480-second overall collaboration budget and a 240-second per-agent result timeout, and permits one bounded retry for an agent call that fails before timeout. Timed-out work is cancelled when still queued; running model calls have no ability to modify state or invoke tools. A thread-safe task tracker claims each agent task ID once and records RUNNING, COMPLETED, FAILED, or CANCELLED status. Completed results remain available when another task fails.

Example: if research, coding review, and evidence analysis are all selected, those three execute concurrently up to the configured cap. The Review Agent waits for the parallel stage to finish, then reviews the combined messages. Setting `SENTINEL_AGENT_MAX_CONCURRENCY=1` forces the independent stage to execute serially for constrained environments. Every actual search or file read still uses the existing central executor; approvals, permissions, and guardrails remain in force.

Parallel tests: `python -m unittest tests.test_collaboration -v`. Full regression suite: `python -m unittest discover -s tests -v`.

Known limitations: specialist calls are threads within one process and do not survive process termination; interrupted runs are retried by starting a new collaboration run rather than resuming thread state. A timed-out in-flight Gemini request cannot be forcibly stopped by Python, but it has no tool capability and its late output is ignored. Parallelism applies only to independent analysis stages; dependency-bearing tool plans remain sequential in the existing task executor.

## Phase 15: Observability and monitoring

Sentinel persists structured operational events in the existing SQLite database. Events include an ISO timestamp, execution and task identifiers when available, category, event name, status, duration, retry count, categorized errors, and small redacted metadata. Event rows are append-only and hash-linked; `system diagnostics` checks the chain for accidental or unauthorized edits. Logging is best effort and never grants permission or blocks a tool.

Monitoring commands are available directly in the terminal conversation:

- `system health` checks SQLite integrity/schema, tool registry loading, selected model-provider configuration presence, workspace access, memory access, and unfinished execution recovery state. It does not call a model provider; external connectivity is reported as `not_checked`.
- `system statistics` reports persisted execution totals, outcomes, average duration, task completion rate, retries, and timeouts.
- `execution history` lists persisted executions.
- `agent performance` reports operational completion/failure, retry, and duration statistics for research, coding assistant, analysis, and review tasks. These are operational measures, not model quality or factual accuracy scores.
- `tool statistics` reports persisted tool invocation counts.
- `recent errors` lists persisted categorized failures and security events.
- `system diagnostics` combines health, monitoring-chain verification, and recent error counts.

Credentials, raw request contents, tool arguments, and personal details are not included in monitoring events. Health checks distinguish local configuration presence from external provider connectivity. Persisted logs can still contain operational metadata; access to the workspace and SQLite file should remain restricted. Hash linking detects changes to the chain but does not protect against an attacker who can rewrite the full database and recompute every hash.

Run the full test suite with:

```powershell
python -m unittest discover -s tests -v
```

## Phase 16 production readiness

### Configuration

Runtime configuration is parsed by `sentinel_ai.config` from the process environment and the project-root `.env` file (process environment wins). Secrets are never included in settings reports. Startup validates numeric ranges, model identifiers, log level, workspace and state-directory types. Invalid values stop startup with the setting name and expected range. `GOOGLE_API_KEY` remains optional for startup so non-model diagnostics can run; actual Gemini calls still fail with the existing clear missing-key error. External connectivity is not tested during startup.

| Setting | Default | Accepted values / purpose |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Nonempty model identifier |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Nonempty fallback identifier |
| `GEMINI_ATTEMPT_TIMEOUT_SECONDS` | `30` | 1–300 seconds per model attempt |
| `GEMINI_REQUEST_TIMEOUT_SECONDS` | `120` | 1–1800 seconds across model attempts/fallback |
| `GEMINI_MAX_ATTEMPTS` | `3` | 1–8 attempts; only existing transient-provider retry rules apply |
| `GEMINI_RETRY_BACKOFF_SECONDS` | `1` | 0–60 seconds base jitter ceiling |
| `SENTINEL_SPECIALIST_RETRIES` | `1` | 0–3 model retries for a specialist |
| `SENTINEL_AGENT_MAX_CONCURRENCY` | `3` | 1–4 independent specialist tasks |
| `SENTINEL_WORKSPACE` | `sentinel_workspace` | Workspace directory; existing path restrictions still apply |
| `SENTINEL_MEMORY_DATABASE` | workspace `.sentinel/sentinel_memory.sqlite3` | Optional SQLite path, constrained to the workspace |
| `SENTINEL_STATE_DIRECTORY` | `.sentinel-ai` | Approval and LangGraph checkpoint directory |
| `SENTINEL_DATABASE_TIMEOUT_SECONDS` | `10` | 0.1–120 seconds waiting for SQLite locks |
| `SENTINEL_EXECUTION_TIMEOUT_SECONDS` | `900` | 1–86400 seconds per task plan |
| `SENTINEL_MAX_RECOVERY_RETRIES` | `2` | 0–8; side-effecting tools remain non-retryable |
| `SENTINEL_MAX_REPLANS` | `3` | 0–10 recovery replans |
| `SENTINEL_MAX_TASKS_PER_PLAN` | `5` | 1–20 validated tasks per plan |
| `SENTINEL_LOG_LEVEL` | `INFO` | DEBUG, INFO, WARNING, ERROR, or CRITICAL |
| `SENTINEL_LOG_FILE` | unset | Optional log file inside workspace or state directory |

The existing `.env` format remains compatible. New optional examples are in `.env.example`; no existing `.env` edits are required.

### Startup and shutdown

Run `python scripts/run_agent.py`. Startup validates settings, checks workspace readability/writability and abandoned temporary operations, initializes and integrity-checks the memory database, and validates existing approval/checkpoint databases. It reports only whether Gemini key configuration is present, not its value, and makes no provider request. It reports interrupted executions for explicit recovery; it does not auto-run tools or treat pending approvals as consent.

Ctrl+C/SIGTERM stops new requests and lets in-flight task work finish its current safe task boundary. Planned executions are marked PAUSED and persisted. Completed steps remain completed. Pending approvals stay in SQLite and still require the existing fresh approval/revalidation flow after recovery. Specialist worker pools cancel queued work and wait for bounded running calls to exit.

### SQLite backup and restore

Stop Sentinel before restoring a live database. Backups use SQLite's online backup API, then run `PRAGMA quick_check` before publishing the new backup. The destination must not already exist. Example:

```python
from sentinel_ai.memory.memory_store import MemoryStore

store = MemoryStore()
backup = store.backup_to(store.workspace / "backups" / "sentinel-memory-2026-12-22.sqlite3")
# Restore only while the application is stopped:
store.restore_from(backup, confirm_overwrite=True)
```

Restore validates SQLite integrity, expected tables, and required migration versions before replacing the target. If the destination exists, `confirm_overwrite=True` is mandatory. A failed validation leaves the current database in place. Checkpoint databases expose equivalent `backup_to()` and `restore_from()` methods on `SQLiteSaver`; approval databases can use `sentinel_ai.runtime.database.backup_database` and `restore_database` with `required_tables={"approvals"}`. Keep backups access-controlled: SQLite files are not encrypted by Sentinel.

### Recovery and operational limits

Use `Continue my previous unfinished task` to explicitly resume interrupted plans. The executor preserves successful work, revalidates dependencies, arguments, guardrails, permissions, and approvals, and does not replay consumed approvals. Network read operations retain bounded retries; file creation and other side effects are never retried automatically by the task executor.

Workspace-created text files are published with exclusive no-overwrite semantics. On filesystems that disallow hard links, the implementation falls back to exclusive file creation and removes the file if a write error occurs. Sentinel startup reports and cleans only Sentinel-owned stale temporary files older than 24 hours.

SQLite uses local locking and validated backups but is intended for a single-machine deployment, not concurrent multi-host access over a network filesystem. Shutdown is cooperative: an in-progress provider call runs until its configured timeout. The terminal entry point handles one request per process invocation; long-running service supervision and remote health endpoints are not part of this phase.

## Phase 17 interactive web dashboard

The dashboard adds a standard-library HTTP API and static HTML/CSS/JavaScript interface under `sentinel_ai.dashboard`. It reuses `run_agent`, LangGraph checkpoints, `ApprovalManager`, `MemoryStore`, and Phase 15 monitoring. No web framework or frontend package is required; package metadata includes the static dashboard assets. The CLI remains available through `python scripts/run_agent.py`.

### Install and start

From the project root, install the existing package and start the dashboard:

```powershell
python -m pip install -e .
$env:SENTINEL_DASHBOARD_TOKEN = (python -c "import secrets; print(secrets.token_urlsafe(32))")
python scripts/run_dashboard.py
```

The server binds to `127.0.0.1` by default and prints the local address but never prints the token. The token must be 24–512 characters. If a dashboard token is already present in the process environment or project `.env`, the shell assignment can be omitted. The existing `.env` does not need to be edited. Open the printed address and enter the token once; the server issues an eight-hour, HttpOnly, SameSite=Strict session cookie. Dashboard endpoints are not exposed to other hosts by default.

### Features

- Dark responsive chat with multiple isolated conversation sessions, persisted conversation history, asynchronous request status, task stages, and tool activity.
- Execution history and details with persisted tasks, dependencies, assigned agents, retries, status, and pause/resume/cancel controls.
- Approval history with exact arguments and approve/reject controls. The API resumes the existing LangGraph interrupt; the graph performs the existing approval decision, guardrail revalidation, permission checks, and central tool dispatch.
- System health, actual execution/task statistics, tool usage, specialist-agent operational metrics, and recent errors from SQLite.

### API

All routes except the static UI and login require the dashboard session cookie. JSON request bodies are size-limited and validated. There is no CORS configuration, and the API is bound to loopback.

| Method and path | Purpose |
| --- | --- |
| `POST /api/login` | Exchange `{ "token": "..." }` for an HttpOnly session cookie |
| `POST /api/logout` | End the dashboard session |
| `GET /api/sessions` | List this session's conversation IDs |
| `POST /api/sessions` | Create an isolated conversation |
| `GET /api/conversations/{id}/messages` | Read this session's conversation history |
| `POST /api/chat` | Queue `{ "conversation_id": "...", "message": "..." }` through `run_agent` |
| `GET /api/executions` | List this session's live and persisted executions |
| `GET /api/executions/{id}` | Read execution details, task records, and event progress |
| `POST /api/executions/{id}/pause` | Request a safe-boundary pause |
| `POST /api/executions/{id}/resume` | Resume a persisted execution through Phase 14 recovery |
| `POST /api/executions/{id}/cancel` | Request cancellation at a safe task boundary |
| `GET /api/approvals` | Read this session's approval history |
| `POST /api/approvals/{id}/decision` | Submit `{ "decision": "APPROVED" }` or `REJECTED` to the existing graph interrupt |
| `GET /api/monitoring` | Read system health, statistics, and recent errors |

Chat and approval resumes run on bounded worker threads and are serialized through a dashboard graph lock to protect the persistent LangGraph checkpointer. Approvals detached from a live dashboard graph are not actionable from the dashboard; recover the execution to request a fresh approval. Dashboard sessions are in memory and expire on server restart. Execution and approval records remain persisted.

### Security and limitations

The frontend has no direct database or tool interface. Chat requests call `run_agent`; approval decisions call `resume_agent`; execution controls call existing `MemoryStore` state transitions and `resume_task_execution`. The server validates conversation ownership, rejects cross-session execution access, rate-limits failed logins, uses restrictive response headers, and never returns API credentials. Approval actions use the exact arguments captured in the LangGraph checkpoint and pass through existing security revalidation.

The dashboard is intended for local, single-operator use. Do not bind it to a public interface or put it behind a proxy without adding TLS and an appropriate authentication boundary. Session cookies and live approval-to-graph associations are process-local; after restart, use Sentinel's explicit recovery flow for pending work. Running requests are allowed to reach the existing tool/task safe boundary during shutdown. Web-page output and model output remain untrusted.

Run dashboard API and existing regression tests with:

```powershell
python -m unittest discover -s tests -v
```

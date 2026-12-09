# Aurora Chatbot

Aurora is a customer-facing support chatbot. It runs on any **OpenAI-compatible** chat-completions endpoint (OpenAI, Groq, Google Gemini, OpenRouter, ...) by default, and on **Claude Fable 5.1** (`claude-fable-5-1`) or an offline demo backend when selected. It has a FastAPI backend that streams replies over Server-Sent Events, keeps conversations in SQLite, runs a tool loop (knowledge-base search and current time), and serves a single-page chat UI that needs no build step.

## Features

- **Pluggable provider**: `AURORA_LLM_BACKEND=openai|anthropic|demo` (default `openai`). The browser sees identical SSE events whichever backend runs. On `openai` there is no Claude compaction or prompt caching; old turns are trimmed by a token budget instead.
- **Streaming chat**: `client.beta.messages.stream` (Claude) or `chat.completions` with `stream=True` (OpenAI-compatible) sends text deltas to the browser as SSE. Refusals, `max_tokens`, `pause_turn` and upstream errors arrive as clean `refusal` / `notice` / `error` events.
- **Fable 5.1 compliant**: the code sends no `thinking`, `temperature`, `top_p`, `top_k`, prefill or forced `tool_choice`. Depth is set with `output_config.effort`. Strict tools run under `auto`, and titles come from structured outputs.
- **Refusal fallbacks are on by default**: beta `server-side-fallback-2026-07-01` with `fallbacks="default"`. Turn it off with `AURORA_ENABLE_FALLBACKS=false`.
- **Persistence**: SQLite in WAL mode holds `conversations`, `messages` and `feedback`. Messages are **append-only** (a trigger rejects any UPDATE). Each conversation stores a snapshot of its system prompt.
- **Context management**: client-side *simple compaction*. When the last request used `AURORA_COMPACT_THRESHOLD_TOKENS` or more, the history is summarized and a new window starts from that summary. Older turns, including their thinking blocks, are never edited, so the history-binding check and the prompt cache are both safe.
- **Prompt caching**: a breakpoint on the frozen system prompt, plus automatic caching of the growing history prefix.
- **Tools**: `search_knowledge_base` (BM25 over `config/knowledge_base.json`) and `get_current_time` (IANA timezones), each with a timeout and errors reported as `is_error`.
- **Safety and ops**: rate limits per IP, per session and per API caller; input and body size limits; optional API-key auth; CORS allow-list; request IDs; structured JSON logs; CSP and other security headers; `/health` and `/metrics` (JSON or Prometheus).
- **UI**: conversation sidebar, a safe built-in Markdown renderer (escape-first, XSS-tested), typing effect, stop button, thumbs up/down, copy, export, dark/light theme and a mobile layout.
- **Demo backend**: `AURORA_LLM_BACKEND=demo` runs the whole app, tool loop included, offline with no API key.

## Quick start (Windows PowerShell)

```powershell
cd "04-chatbot-aurora"
.\run.ps1 dev                      # install dependencies + package
Copy-Item .env.example .env        # then paste your key (see 'Run with a free API key')
.\run.ps1 check                    # validate config
.\run.ps1 run                      # http://127.0.0.1:8000
.\run.ps1 demo                     # or: offline demo, no key needed
.\run.ps1 test                     # run the test suite
```

## Run with a free API key

Aurora talks to any OpenAI-compatible endpoint. Several providers offer a free tier **at time of writing; check their sites for current limits and terms** (nothing here is a promise of free usage). Create a key on the provider's site, then run these in PowerShell from the project folder. Settings last for that window only; put them in `.env` to keep them.

```powershell
cd "04-chatbot-aurora"
.\run.ps1 dev        # once: install dependencies
```

**Groq**
```powershell
$env:OPENAI_API_KEY    = "gsk_..."
$env:OPENAI_BASE_URL   = "https://api.groq.com/openai/v1"
$env:AURORA_OPENAI_MODEL = "llama-3.3-70b-versatile"
.\run.ps1 run         # open http://127.0.0.1:8000
```

**Google Gemini** (OpenAI-compatible endpoint, key from Google AI Studio)
```powershell
$env:OPENAI_API_KEY    = "AIza..."
$env:OPENAI_BASE_URL   = "https://generativelanguage.googleapis.com/v1beta/openai/"
$env:AURORA_OPENAI_MODEL = "gemini-2.0-flash"
.\run.ps1 run
```

**OpenRouter** (pick any model whose id ends in `:free`)
```powershell
$env:OPENAI_API_KEY    = "sk-or-..."
$env:OPENAI_BASE_URL   = "https://openrouter.ai/api/v1"
$env:AURORA_OPENAI_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
.\run.ps1 run
```

**OpenAI**
```powershell
$env:OPENAI_API_KEY = "sk-..."
Remove-Item Env:OPENAI_BASE_URL -ErrorAction SilentlyContinue    # default https://api.openai.com/v1
$env:AURORA_OPENAI_MODEL = "gpt-4o-mini"
.\run.ps1 run
```

`AURORA_OPENAI_API_KEY` is accepted as an alternative to `OPENAI_API_KEY`. Check the setup with `.\run.ps1 check` or `curl http://127.0.0.1:8000/health` (`llm_configured` is `true` only when a key is present). With no key, chat requests return the clean `llm_not_configured` error event.

**Switch to Claude or the demo backend**
```powershell
$env:AURORA_LLM_BACKEND = "anthropic"; $env:ANTHROPIC_API_KEY = "sk-ant-..."; .\run.ps1 run   # Claude
.\run.ps1 demo                                                                                # offline, no key
```
Free-tier models vary in tool-calling quality and have small rate limits; a rate-limit reply appears in the chat as a retryable error. Lower `AURORA_OPENAI_MAX_TOKENS` or `AURORA_OPENAI_HISTORY_TOKEN_BUDGET` if a provider rejects requests as too large.

## Quick start (bash / macOS / Linux)

```bash
python -m pip install -r requirements-dev.txt && python -m pip install -e . --no-deps
cp .env.example .env && $EDITOR .env
python -m aurora check
python -m aurora serve             # or: AURORA_LLM_BACKEND=demo python -m aurora serve
python -m pytest -q
```

## Docker

```bash
cp .env.example .env   # set OPENAI_API_KEY (+ OPENAI_BASE_URL) or ANTHROPIC_API_KEY with AURORA_LLM_BACKEND=anthropic
docker compose up -d --build
curl http://localhost:8000/health
```

## API summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness/readiness (DB check, model, tools) |
| GET | `/metrics[?format=prometheus]` | Counters, token totals, tool calls, feedback |
| GET | `/api/config` | Persona name, greeting, suggestions, limits |
| GET/POST | `/api/conversations` | List / create conversations (scoped by `X-Client-Id`) |
| GET/PATCH/DELETE | `/api/conversations/{id}` | Read with messages / rename / delete |
| POST | `/api/conversations/{id}/messages` | Send a message, **SSE stream** reply |
| GET | `/api/conversations/{id}/export?format=md\|html` | Download transcript |
| POST | `/api/messages/{id}/feedback` | `{"rating": "up"\|"down", "comment"?}` |

SSE events: `meta`, `status`, `delta`, `tool`, `notice`, `refusal`, `error`, `done`, `title`.

## Project layout

```
src/aurora/        config, logging, db, persona, tools, context, llm, openai_llm, engine, views, markdown, cli
src/aurora/api/    FastAPI app factory, middleware, routes, schemas
src/aurora/static/ index.html, css/app.css, js/app.js, js/markdown.js, js/theme.js
config/            persona.yaml, knowledge_base.json
tests/             unit + integration tests (offline, scripted fake Anthropic and OpenAI clients)
scripts/           smoke_test.py (against a running server)
```

## Known limitations

- Rate limiters and the one-stream-per-conversation lock live in process memory. Run a single worker, or put a shared limiter (Redis or a gateway) in front when you scale out.
- `X-Client-Id` keeps browsers apart, but it is not user authentication. Put real auth (SSO/session) in front for a logged-in product.
- The demo backend returns canned replies. Real answers need `OPENAI_API_KEY` (any OpenAI-compatible provider) or `ANTHROPIC_API_KEY` with `AURORA_LLM_BACKEND=anthropic`.
- Live provider calls are covered by offline fake-client tests only; behaviour of individual free-tier models (tool calling, limits) can differ.

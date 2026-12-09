"""FastAPI application factory: middleware, security, routes, SSE streaming."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from aurora import __version__
from aurora.api.schemas import ChatRequest, CreateConversation, FeedbackRequest, RenameConversation
from aurora.config import Settings, get_settings
from aurora.db import Conversation, NotFound, Store
from aurora.engine import DEFAULT_TITLE, ChatEngine
from aurora.llm import make_client
from aurora.logging_setup import configure_logging, request_id_var
from aurora.metrics import Metrics
from aurora.persona import Persona, load_persona
from aurora.ratelimit import RateLimiter, retry_after_header
from aurora.tools import KnowledgeBase, ToolRegistry
from aurora.views import display_messages, export_html, export_markdown

log = logging.getLogger("aurora.api")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_RID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_CLIENT_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_CONV_RE = re.compile(r"^[0-9a-f]{32}$")
STREAM_LOCK_TTL_S = 15 * 60

UI_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


@dataclass
class AppState:
    settings: Settings
    store: Store
    persona: Persona
    engine: ChatEngine
    metrics: Metrics
    ip_limiter: RateLimiter
    session_limiter: RateLimiter
    api_limiter: RateLimiter
    active_streams: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- ASGI middleware
class RequestContextMiddleware:
    """Request IDs, body-size limit, security headers, access logs and HTTP metrics.

    Pure ASGI (not BaseHTTPMiddleware) so streaming responses are never buffered.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int, metrics: Metrics):
        self.app = app
        self.max_body = max_body_bytes
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        rid = headers.get("x-request-id", "")
        if not _RID_RE.match(rid):
            rid = uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status_holder = {"status": 500, "started": False}
        path = scope.get("path", "")

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                status_holder["started"] = True
                hdrs = list(message.get("headers", []))
                existing = {k.lower() for k, _ in hdrs}
                extra = {
                    b"x-request-id": rid.encode(),
                    b"x-content-type-options": b"nosniff",
                    b"referrer-policy": b"no-referrer",
                    b"x-frame-options": b"DENY",
                    b"permissions-policy": b"camera=(), microphone=(), geolocation=()",
                }
                if b"content-security-policy" not in existing:
                    extra[b"content-security-policy"] = UI_CSP.encode()
                for k, v in extra.items():
                    if k not in existing:
                        hdrs.append((k, v))
                message["headers"] = hdrs
            await send(message)

        async def error(status: int, code: str, msg: str) -> None:
            body = json.dumps({"error": code, "message": msg, "request_id": rid}).encode()
            await send_wrapper({"type": "http.response.start", "status": status,
                                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})

        try:
            cl = headers.get("content-length")
            if cl is not None and (not cl.isdigit() or int(cl) > self.max_body):
                await error(413, "payload_too_large", f"Request body exceeds {self.max_body} bytes.")
                return
            received = 0

            async def limited_receive() -> Message:
                nonlocal received
                msg = await receive()
                if msg["type"] == "http.request":
                    received += len(msg.get("body", b""))
                    if received > self.max_body:
                        raise _BodyTooLarge()
                return msg

            try:
                await self.app(scope, limited_receive, send_wrapper)
            except _BodyTooLarge:
                if not status_holder["started"]:
                    await error(413, "payload_too_large", f"Request body exceeds {self.max_body} bytes.")
        finally:
            dur = time.perf_counter() - start
            self.metrics.http(status_holder["status"], dur)
            if not path.startswith("/static"):
                log.info(
                    "http request",
                    extra={"method": scope.get("method"), "path": path, "status": status_holder["status"],
                           "duration_ms": round(dur * 1000, 1)},
                )
            request_id_var.reset(token)


class _BodyTooLarge(Exception):
    pass


# --------------------------------------------------------------------------- dependencies
def get_state(request: Request) -> AppState:
    return request.app.state.aurora


def client_ip(request: Request, s: Settings) -> str:
    if s.trust_proxy_headers:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def require_api_key(request: Request, st: AppState = Depends(get_state)) -> None:
    keys = st.settings.api_key_list
    if not keys:
        return
    supplied = request.headers.get("x-api-key", "")
    auth = request.headers.get("authorization", "")
    if not supplied and auth.lower().startswith("bearer "):
        supplied = auth[7:].strip()
    if not supplied or not any(hmac.compare_digest(supplied.encode(), k.encode()) for k in keys):
        raise ApiError(401, "unauthorized", "Missing or invalid API key.", {"WWW-Authenticate": "Bearer"})


def api_rate_limit(request: Request, st: AppState = Depends(get_state)) -> None:
    if not st.settings.rate_limit_enabled:
        return
    ok, retry = st.api_limiter.hit(f"api:{client_ip(request, st.settings)}")
    if not ok:
        st.metrics.inc("rate_limited_total")
        raise ApiError(429, "rate_limited", "Too many requests. Please slow down.", {"Retry-After": retry_after_header(retry)})


def owner_id(request: Request) -> str:
    cid = request.headers.get("x-client-id", "")
    if not cid:
        return "anonymous"
    if not _CLIENT_RE.match(cid):
        raise ApiError(400, "invalid_client_id", "X-Client-Id must be 8-64 characters of [A-Za-z0-9_-].")
    return cid


def _conv_id(conversation_id: str) -> str:
    if not _CONV_RE.match(conversation_id):
        raise ApiError(404, "not_found", "Conversation not found.")
    return conversation_id


async def load_conversation(st: AppState, cid: str, owner: str) -> Conversation:
    try:
        return await st.store.a("get_conversation", _conv_id(cid), owner)
    except NotFound:
        raise ApiError(404, "not_found", "Conversation not found.") from None


# --------------------------------------------------------------------------- factory
def create_app(settings: Settings | None = None, client: Any = None) -> FastAPI:
    s = settings or get_settings()
    configure_logging(s.log_level, s.log_json)
    metrics = Metrics()
    store = Store(s.database_path)
    persona = load_persona(s.persona_path)
    tools = ToolRegistry(KnowledgeBase.from_file(s.knowledge_base_path)) if s.enable_tools else None
    engine = ChatEngine(s, store, client if client is not None else make_client(s), tools, metrics)
    state = AppState(
        settings=s, store=store, persona=persona, engine=engine, metrics=metrics,
        ip_limiter=RateLimiter(s.rate_limit_ip_per_minute),
        session_limiter=RateLimiter(s.rate_limit_session_per_minute),
        api_limiter=RateLimiter(s.rate_limit_api_per_minute),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info("aurora starting", extra={"version": __version__, "model": s.model, "backend": s.llm_backend,
                                           "tools": bool(tools), "fallbacks": s.enable_fallbacks})
        if not s.llm_configured:
            log.warning("%s not set - chat requests will return llm_not_configured", s.missing_key_name)
        yield
        close = getattr(engine.client, "close", None)
        if close is not None:
            try:
                await close()
            except Exception:  # pragma: no cover
                pass
        store.close()

    app = FastAPI(title="Aurora Chatbot API", version=__version__, lifespan=lifespan,
                  docs_url="/docs", redoc_url=None)
    app.state.aurora = state

    if s.cors_origin_list:
        app.add_middleware(
            CORSMiddleware, allow_origins=s.cors_origin_list, allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Client-Id", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
        )
    app.add_middleware(RequestContextMiddleware, max_body_bytes=s.max_body_bytes, metrics=metrics)

    # ---- error handlers --------------------------------------------------
    def _err(status: int, code: str, message: str, headers: dict[str, str] | None = None, details: Any = None) -> JSONResponse:
        body: dict[str, Any] = {"error": code, "message": message, "request_id": request_id_var.get()}
        if details is not None:
            body["details"] = details
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _err(exc.status, exc.code, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return _err(422, "validation_error", "Invalid request.", details=details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _err(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return _err(500, "internal_error", "Internal server error.")

    # ---- ops endpoints ---------------------------------------------------
    @app.get("/health", tags=["ops"])
    async def health() -> JSONResponse:
        try:
            db_ok = await store.a("ping")
        except Exception:
            db_ok = False
        body = {
            "status": "ok" if db_ok else "degraded", "version": __version__, "model": s.model,
            "backend": s.llm_backend, "llm_configured": s.llm_configured, "database": "ok" if db_ok else "error",
            "tools": tools.names if tools else [], "fallbacks_enabled": s.enable_fallbacks,
        }
        return JSONResponse(body, status_code=200 if db_ok else 503)

    @app.get("/metrics", tags=["ops"])
    async def metrics_endpoint(request: Request, format: str = "json") -> Response:
        if not s.metrics_public:
            require_api_key(request, state)
        fb = await store.a("feedback_counts")
        if format == "prometheus":
            return PlainTextResponse(
                metrics.prometheus({"feedback_up_total": fb["up"], "feedback_down_total": fb["down"]}),
                media_type="text/plain; version=0.0.4",
            )
        return JSONResponse({**metrics.snapshot(), "feedback": fb, "model": s.model})

    # ---- UI --------------------------------------------------------------
    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ---- API -------------------------------------------------------------
    @app.get("/api/config", tags=["chat"])
    async def public_config() -> dict[str, Any]:
        return {
            "name": persona.name, "company": persona.company, "tagline": persona.tagline,
            "greeting": persona.greeting, "suggestions": persona.suggestions,
            "max_input_chars": s.max_input_chars, "auth_required": bool(s.api_key_list),
            "model": s.model, "demo": s.llm_backend == "demo",
        }

    api = APIRouter(prefix="/api", dependencies=[Depends(require_api_key), Depends(api_rate_limit)])

    @api.get("/conversations", tags=["conversations"])
    async def list_conversations(owner: str = Depends(owner_id), limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        convs = await store.a("list_conversations", owner, limit, offset)
        return {"conversations": [c.public() for c in convs]}

    @api.post("/conversations", status_code=201, tags=["conversations"])
    async def create_conversation(body: CreateConversation | None = None, owner: str = Depends(owner_id)) -> dict[str, Any]:
        title = (body.title.strip() if body and body.title else "") or DEFAULT_TITLE
        conv = await store.a(
            "create_conversation", owner, persona.build_system_prompt(tools is not None), persona.version, title
        )
        if body and body.title:
            await store.a("set_title", conv.id, owner, title, True)
        state.metrics.inc("conversations_created_total")
        return conv.public()

    @api.get("/conversations/{conversation_id}", tags=["conversations"])
    async def get_conversation(conversation_id: str, owner: str = Depends(owner_id)) -> dict[str, Any]:
        conv = await load_conversation(state, conversation_id, owner)
        rows = await store.a("messages", conv.id)
        return {**conv.public(), "messages": display_messages(rows)}

    @api.patch("/conversations/{conversation_id}", tags=["conversations"])
    async def rename_conversation(conversation_id: str, body: RenameConversation, owner: str = Depends(owner_id)) -> dict[str, Any]:
        conv = await load_conversation(state, conversation_id, owner)
        await store.a("set_title", conv.id, owner, body.title.strip(), True)
        conv = await load_conversation(state, conversation_id, owner)
        return conv.public()

    @api.delete("/conversations/{conversation_id}", status_code=204, tags=["conversations"])
    async def delete_conversation(conversation_id: str, owner: str = Depends(owner_id)) -> Response:
        if conversation_id in state.active_streams:
            raise ApiError(409, "conversation_busy", "A reply is still being generated for this conversation.")
        if not await store.a("delete_conversation", _conv_id(conversation_id), owner):
            raise ApiError(404, "not_found", "Conversation not found.")
        return Response(status_code=204)

    @api.get("/conversations/{conversation_id}/export", tags=["conversations"])
    async def export_conversation(conversation_id: str, format: str = "md", owner: str = Depends(owner_id)) -> Response:
        conv = await load_conversation(state, conversation_id, owner)
        rows = await store.a("messages", conv.id)
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", conv.title).strip("-")[:40] or "conversation"
        if format == "html":
            return Response(
                export_html(conv, rows, persona.name), media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.html"',
                         "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
            )
        if format != "md":
            raise ApiError(400, "invalid_format", "format must be 'md' or 'html'.")
        return Response(export_markdown(conv, rows, persona.name), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'})

    @api.post("/messages/{message_id}/feedback", tags=["feedback"])
    async def feedback(message_id: int, body: FeedbackRequest, owner: str = Depends(owner_id)) -> dict[str, Any]:
        try:
            await store.a("set_feedback", message_id, owner, 1 if body.rating == "up" else -1, body.comment)
        except NotFound:
            raise ApiError(404, "not_found", "Message not found.") from None
        state.metrics.inc(f"feedback_{body.rating}_total")
        return {"message_id": message_id, "rating": body.rating}

    @api.post("/conversations/{conversation_id}/messages", tags=["chat"])
    async def send_message(conversation_id: str, body: ChatRequest, request: Request, owner: str = Depends(owner_id)) -> Response:
        if len(body.content) > s.max_input_chars:
            raise ApiError(413, "message_too_long", f"Message exceeds {s.max_input_chars} characters.")
        conv = await load_conversation(state, conversation_id, owner)
        if s.rate_limit_enabled:
            ok, retry = state.ip_limiter.hit(f"chat-ip:{client_ip(request, s)}")
            if ok:
                ok, retry = state.session_limiter.hit(f"chat-session:{conv.id}")
            if not ok:
                state.metrics.inc("rate_limited_total")
                raise ApiError(429, "rate_limited", "You're sending messages too quickly. Please wait a moment.",
                               {"Retry-After": retry_after_header(retry)})
        now = time.monotonic()
        started = state.active_streams.get(conv.id)
        if started is not None and now - started < STREAM_LOCK_TTL_S:
            raise ApiError(409, "conversation_busy", "A reply is already being generated for this conversation.")
        state.active_streams[conv.id] = now

        async def events() -> AsyncIterator[dict[str, str]]:
            metrics.stream_started()
            try:
                async for name, data in engine.stream_reply(conv, body.content):
                    yield {"event": name, "data": json.dumps(data, ensure_ascii=False)}
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("stream failed", extra={"conversation_id": conv.id})
                metrics.inc("errors_total")
                yield {"event": "error", "data": json.dumps({"code": "internal_error", "message": "Something went wrong.", "retryable": True})}
            finally:
                state.active_streams.pop(conv.id, None)
                metrics.stream_finished()

        return EventSourceResponse(
            events(), ping=15,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id_var.get()},
        )

    app.include_router(api)
    return app

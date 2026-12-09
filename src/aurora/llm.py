"""Anthropic client factory and request construction for Claude Fable 5.1.

Rules encoded here (see docs/ and README):
* Never send ``thinking`` (always-on adaptive), ``budget_tokens``, ``temperature``,
  ``top_p`` or ``top_k`` - Fable 5.1 returns 400 for those.
* Depth is controlled with ``output_config.effort``.
* No assistant prefill; no forced ``tool_choice`` (only ``auto`` / ``none``).
* Server-side refusal fallbacks are on by default: beta
  ``server-side-fallback-2026-07-01`` with ``fallbacks="default"``.
* Prompt caching: explicit breakpoint on the frozen system prompt plus top-level
  automatic caching, which places a breakpoint on the last cacheable block
  (the growing history prefix).
"""

from __future__ import annotations

from typing import Any

import anthropic

from aurora.config import Settings

FORBIDDEN_PARAMS = frozenset({"thinking", "temperature", "top_p", "top_k", "budget_tokens"})


def make_client(settings: Settings) -> Any:
    """Return an async client exposing ``.beta.messages.stream`` / ``.create``."""
    if settings.llm_backend == "demo":
        from aurora.demo_llm import DemoAnthropic

        return DemoAnthropic()
    if settings.llm_backend == "openai":
        from aurora.openai_llm import make_openai_client

        return make_openai_client(settings)
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    return anthropic.AsyncAnthropic(
        api_key=key or None,  # None => SDK resolves ANTHROPIC_API_KEY / auth token / profile
        timeout=anthropic.Timeout(settings.request_timeout_s, connect=10.0),
        max_retries=settings.max_retries,
    )


def build_params(
    settings: Settings,
    *,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    effort: str,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    output_format: dict[str, Any] | None = None,
    resume_paused: bool = False,
) -> dict[str, Any]:
    """Build kwargs for ``client.beta.messages.stream`` / ``.create``.

    ``resume_paused`` permits a trailing assistant turn only when re-sending a
    ``pause_turn`` response unchanged (the documented continuation, not a prefill).
    """
    if tool_choice is not None and tool_choice.get("type") not in {"auto", "none"}:
        raise ValueError("Claude Fable 5.1 only accepts tool_choice auto/none")
    if messages and messages[-1]["role"] == "assistant" and not resume_paused:
        raise ValueError("assistant prefill is not supported on Claude Fable 5.1")

    system_block: dict[str, Any] = {"type": "text", "text": system}
    if settings.enable_prompt_caching:
        system_block["cache_control"] = {"type": "ephemeral"}

    output_config: dict[str, Any] = {"effort": effort}
    if output_format is not None:
        output_config["format"] = output_format

    params: dict[str, Any] = {
        "model": settings.model,
        "max_tokens": max_tokens,
        "system": [system_block],
        "messages": messages,
        "output_config": output_config,
    }
    if settings.enable_prompt_caching:
        params["cache_control"] = {"type": "ephemeral"}
    if tools:
        params["tools"] = tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
    betas: list[str] = []
    if settings.enable_fallbacks:
        betas.append(settings.fallback_beta)
        params["fallbacks"] = "default"
    if betas:
        params["betas"] = betas
    assert not FORBIDDEN_PARAMS & params.keys()
    return params


def classify_error(exc: BaseException) -> tuple[str, str, bool]:
    """Map SDK exceptions to (code, user-facing message, retryable)."""
    if isinstance(exc, anthropic.RateLimitError):
        return "upstream_rate_limited", "Aurora is getting a lot of requests right now. Please try again in a moment.", True
    if isinstance(exc, anthropic.AuthenticationError):
        return "upstream_auth", "The assistant is not configured correctly. Please contact support.", False
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "upstream_permission", "The assistant is not configured correctly. Please contact support.", False
    if isinstance(exc, anthropic.NotFoundError):
        return "upstream_not_found", "The configured model is unavailable. Please contact support.", False
    if isinstance(exc, anthropic.BadRequestError):
        return "upstream_bad_request", "The request could not be processed. Please start a new conversation if this persists.", False
    if isinstance(exc, anthropic.APITimeoutError):
        return "upstream_timeout", "The assistant took too long to respond. Please try again.", True
    if isinstance(exc, anthropic.APIConnectionError):
        return "upstream_unavailable", "Could not reach the assistant service. Please try again.", True
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code >= 500 or exc.status_code == 529:
            return "upstream_unavailable", "The assistant service is temporarily unavailable. Please try again.", True
        return "upstream_error", "The assistant service returned an error.", False
    return "internal_error", "Something went wrong while generating the reply.", False

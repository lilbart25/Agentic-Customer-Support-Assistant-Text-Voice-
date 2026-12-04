"""Groq chat client: per-call timeout, retry with backoff, rotation across keys.

Keys come from GROQ_API_KEYS (comma-separated) in .env. Keys are never logged;
events refer to a key by its position (key 1, key 2, ...).

Retry rules:
- 429 rate limit: move to the next key straight away. Sleep only once every key has
  been tried, honouring retry-after if Groq sends it.
- 401/403: that key is disabled for the life of the client, move to the next one.
- timeout, connection error, 5xx: back off, then try again on the next key.
- any other 4xx (bad request): not retried, the request itself is wrong.
When attempts run out, LLMError is raised. Callers decide what failure means: the
guards treat it as "block", never as "allow".
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import groq
from dotenv import load_dotenv

from src.log import log_event

load_dotenv()

SMALL_MODEL = os.getenv("GROQ_SMALL_MODEL", "openai/gpt-oss-20b")
LARGE_MODEL = os.getenv("GROQ_LARGE_MODEL", "openai/gpt-oss-120b")

# gpt-oss models reason before answering. Reasoning tokens count against the completion
# budget, so callers' max_tokens must leave room for them. "low" keeps latency down for
# narrow classification tasks.
REASONING_PREFIXES = ("openai/gpt-oss",)
DEFAULT_REASONING_EFFORT = "low"

RETRYABLE = (groq.APIConnectionError, groq.InternalServerError)  # timeout is a connection error
KEY_REJECTED = (groq.AuthenticationError, groq.PermissionDeniedError)


def load_keys() -> list[str]:
    """Keys from GROQ_API_KEYS, or GROQ_API_KEY (the SDK's usual name). Either may be a comma list."""
    raw = os.getenv("GROQ_API_KEYS") or os.getenv("GROQ_API_KEY", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


class LLMError(Exception):
    """The call failed for good: attempts exhausted, no usable key, or bad output."""


@dataclass
class LLMResult:
    text: str
    model: str
    key_index: int  # 1-based, for logs
    attempts: int
    latency_ms: float
    data: dict[str, Any] | None = field(default=None)
    prompt_tokens: int | None = None       # as reported by Groq; None if the response had no usage
    completion_tokens: int | None = None   # includes reasoning tokens on gpt-oss


class LLMClient:
    def __init__(
        self,
        keys: list[str],
        *,
        timeout: float = 8.0,
        max_attempts: int = 4,
        backoff_base: float = 0.5,
        backoff_max: float = 4.0,
        client_factory: Callable[..., Any] = groq.AsyncGroq,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if not keys:
            raise ValueError("no Groq API keys configured (GROQ_API_KEYS)")
        # max_retries=0: the SDK's own retries are off so every retry is ours and logged.
        self._clients = [client_factory(api_key=k, timeout=timeout, max_retries=0) for k in keys]
        self._current = 0
        self._disabled: set[int] = set()
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self._sleep = sleep
        # Per-label totals of successful calls: {"router": {"calls", "prompt_tokens", "completion_tokens"}}.
        self.usage: dict[str, dict[str, int]] = {}

    @classmethod
    def from_env(cls, **kwargs) -> "LLMClient":
        return cls(load_keys(), **kwargs)

    def __repr__(self) -> str:
        return f"LLMClient(keys={len(self._clients)}, disabled={len(self._disabled)})"

    @property
    def active_keys(self) -> int:
        return len(self._clients) - len(self._disabled)

    def _pick_key(self) -> int:
        for step in range(len(self._clients)):
            idx = (self._current + step) % len(self._clients)
            if idx not in self._disabled:
                self._current = idx
                return idx
        raise LLMError("every Groq key was rejected (401/403)")

    def _rotate(self) -> None:
        self._current = (self._current + 1) % len(self._clients)

    def _backoff(self, attempt: int, retry_after: float | None = None) -> float:
        delay = self.backoff_base * 2 ** (attempt - 1)
        if retry_after is not None:
            delay = max(delay, retry_after)
        return min(delay, self.backoff_max)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout: float | None = None,
        label: str = "",
    ) -> LLMResult:
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "timeout": timeout or self.timeout,
        }
        if json_schema is not None:
            # Strict mode: decoding is constrained to the schema (supported on gpt-oss).
            request["response_format"] = {"type": "json_schema", "json_schema": {
                "name": label or "output", "strict": True, "schema": json_schema}}
        elif json_mode:
            request["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            request["max_completion_tokens"] = max_tokens  # includes reasoning tokens
        if model.startswith(REASONING_PREFIXES):
            request["reasoning_effort"] = reasoning_effort or DEFAULT_REASONING_EFFORT

        last_error = "none"
        for attempt in range(1, self.max_attempts + 1):
            idx = self._pick_key()
            started = time.perf_counter()
            try:
                response = await self._clients[idx].chat.completions.create(**request)
            except KEY_REJECTED as exc:
                self._disabled.add(idx)
                last_error = type(exc).__name__
                log_event("llm_key_disabled", label=label, key=idx + 1, error=last_error)
                continue
            except groq.RateLimitError as exc:
                last_error = type(exc).__name__
                self._rotate()
                delay = 0.0
                if attempt % max(self.active_keys, 1) == 0:  # every key has had a go
                    delay = self._backoff(attempt, retry_after_seconds(exc))
                log_event("llm_retry", label=label, key=idx + 1, attempt=attempt,
                          error=last_error, sleep_s=delay)
                if delay:
                    await self._sleep(delay)
                continue
            except RETRYABLE as exc:
                last_error = type(exc).__name__
                self._rotate()
                delay = self._backoff(attempt)
                log_event("llm_retry", label=label, key=idx + 1, attempt=attempt,
                          error=last_error, sleep_s=delay)
                await self._sleep(delay)
                continue
            except groq.APIStatusError as exc:
                log_event("llm_error", label=label, key=idx + 1, status=exc.status_code)
                raise LLMError(f"request rejected with status {exc.status_code}") from exc

            latency_ms = (time.perf_counter() - started) * 1000
            text = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            totals = self.usage.setdefault(label, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            totals["calls"] += 1
            totals["prompt_tokens"] += prompt_tokens or 0
            totals["completion_tokens"] += completion_tokens or 0
            log_event("llm_ok", label=label, model=model, key=idx + 1, attempt=attempt,
                      latency_ms=round(latency_ms, 1), prompt_tokens=prompt_tokens,
                      completion_tokens=completion_tokens)
            return LLMResult(text=text, model=model, key_index=idx + 1, attempts=attempt,
                             latency_ms=latency_ms, prompt_tokens=prompt_tokens,
                             completion_tokens=completion_tokens)

        log_event("llm_gave_up", label=label, attempts=self.max_attempts, error=last_error)
        raise LLMError(f"gave up after {self.max_attempts} attempts (last: {last_error})")

    async def complete_json(self, messages: list[dict[str, str]], *, schema: dict[str, Any] | None = None,
                            **kwargs) -> LLMResult:
        """Like complete(), but the reply must be a JSON object. Anything else is LLMError.

        With a schema, strict structured output is requested; callers still validate.
        """
        result = await self.complete(messages, json_mode=True, json_schema=schema, **kwargs)
        try:
            data = json.loads(result.text)
        except json.JSONDecodeError as exc:
            raise LLMError("model returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMError("model returned JSON that is not an object")
        result.data = data
        return result


def retry_after_seconds(exc: groq.RateLimitError) -> float | None:
    value = exc.response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None

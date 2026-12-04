"""Provider resilience for STT and TTS: timeouts, one retry, fallback, circuit breaker,
and fault injection for the demo.

A provider chain is a list of steps tried in order. Each step gets a per-call timeout. A
fast transient error (network, rate limit) is retried once; a timeout is not, because the
time is already spent: the chain moves to the next step. Auth errors are never retried. A
step whose circuit breaker is open is skipped. The whole chain also has a deadline, so the
worst case is bounded (STT: 8 s) rather than the sum of every timeout. If every step fails,
the caller gets ChainFailed and decides what to say (STT: "please say that again").

Fault injection (environment variables, read once per process):
    FAIL_STT_AT_TURN=3   FAIL_TTS_AT_TURN=2   FAIL_MODE=timeout|auth|network
    FAIL_TARGET=primary|all     (default primary: only the first step of the chain fails)
The injected fault is raised inside the step, so it goes through exactly the same timeout,
retry and fallback code as a real failure.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from src.log import log_event


class ProviderError(Exception):
    """A provider call failed. `transient` errors are worth one retry."""

    transient = True


class ProviderAuthError(ProviderError):
    transient = False


class ProviderNetworkError(ProviderError):
    transient = True


class ChainFailed(Exception):
    """Every step of a provider chain failed (or was skipped by its breaker)."""


class CircuitBreaker:
    """Open after `threshold` consecutive failures; while open the step is skipped. After
    `cooldown_s` one trial call is let through (half-open): success closes it, failure
    re-opens it for another cooldown."""

    def __init__(self, name: str, threshold: int = 3, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.name, self.threshold, self.cooldown_s, self._clock = name, threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self._clock() - self.opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        if self.opened_at is not None:
            log_event("breaker_closed", provider=self.name)
        self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            self.opened_at = self._clock()
            log_event("breaker_open", provider=self.name, failures=self.failures, cooldown_s=self.cooldown_s)


@dataclass(frozen=True)
class FaultPlan:
    stt_turn: int | None = None
    tts_turn: int | None = None
    mode: str = "network"
    target: str = "primary"

    @classmethod
    def from_env(cls) -> "FaultPlan":
        def turn(name: str) -> int | None:
            value = os.getenv(name)
            return int(value) if value else None
        return cls(turn("FAIL_STT_AT_TURN"), turn("FAIL_TTS_AT_TURN"),
                   os.getenv("FAIL_MODE", "network"), os.getenv("FAIL_TARGET", "primary"))

    def should_fail(self, kind: str, turn_id: int, step_index: int) -> bool:
        turn = self.stt_turn if kind == "stt" else self.tts_turn
        return turn == turn_id and (self.target == "all" or step_index == 0)

    async def inject(self) -> None:
        """Raise (or hang, for timeout) the way the real failure would."""
        if self.mode == "timeout":
            await asyncio.sleep(3600)  # the step's timeout cuts this off
        if self.mode == "auth":
            raise ProviderAuthError("injected: invalid API key")
        raise ProviderNetworkError("injected: network unreachable")


@dataclass
class Step:
    name: str
    call: Callable[..., Awaitable[Any]]
    timeout_s: float
    retries: int = 1
    breaker: CircuitBreaker | None = None
    backoff_s: float = 0.2


@dataclass
class ChainResult:
    value: Any
    provider: str
    attempts: list[dict[str, Any]] = field(default_factory=list)


async def run_chain(kind: str, steps: list[Step], *args: Any, turn_id: int = 0,
                    faults: FaultPlan | None = None, deadline_s: float | None = None,
                    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                    clock: Callable[[], float] = time.monotonic, **kwargs: Any) -> ChainResult:
    attempts: list[dict[str, Any]] = []
    chain_started = clock()

    def remaining() -> float:
        return float("inf") if deadline_s is None else deadline_s - (clock() - chain_started)

    for index, step in enumerate(steps):
        if remaining() <= 0:
            attempts.append({"provider": step.name, "skipped": "deadline"})
            log_event(f"{kind}_skip", turn_id=turn_id, provider=step.name, reason="deadline")
            continue
        if step.breaker is not None and not step.breaker.allow():
            attempts.append({"provider": step.name, "skipped": "breaker_open"})
            log_event(f"{kind}_skip", turn_id=turn_id, provider=step.name, reason="breaker_open")
            continue
        for attempt in range(1, step.retries + 2):
            budget = min(step.timeout_s, remaining())
            if budget <= 0:
                break
            started = time.perf_counter()
            try:
                async def call() -> Any:
                    if faults is not None and faults.should_fail(kind, turn_id, index):
                        log_event(f"{kind}_fault_injected", turn_id=turn_id, provider=step.name, mode=faults.mode)
                        await faults.inject()
                    return await step.call(*args, **kwargs)
                value = await asyncio.wait_for(call(), timeout=budget)
            except (ProviderError, asyncio.TimeoutError, OSError) as exc:
                timed_out = isinstance(exc, asyncio.TimeoutError)
                transient = not timed_out and (not isinstance(exc, ProviderError) or exc.transient)
                error = "timeout" if timed_out else type(exc).__name__
                attempts.append({"provider": step.name, "attempt": attempt, "error": error})
                log_event(f"{kind}_fail", turn_id=turn_id, provider=step.name, attempt=attempt, error=error,
                          detail=str(exc)[:120], ms=round((time.perf_counter() - started) * 1000, 1))
                if step.breaker is not None:
                    step.breaker.record_failure()
                if transient and attempt <= step.retries and (step.breaker is None or step.breaker.allow()):
                    await sleep(step.backoff_s * attempt)
                    continue
                break  # next step
            if step.breaker is not None:
                step.breaker.record_success()
            attempts.append({"provider": step.name, "attempt": attempt, "ok": True})
            log_event(f"{kind}_ok", turn_id=turn_id, provider=step.name, attempt=attempt,
                      ms=round((time.perf_counter() - started) * 1000, 1))
            return ChainResult(value, step.name, attempts)
    log_event(f"{kind}_chain_failed", turn_id=turn_id, attempts=attempts)
    raise ChainFailed(attempts)

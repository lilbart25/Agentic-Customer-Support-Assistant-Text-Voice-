"""Scripted stand-in for groq.AsyncGroq, so client behaviour is tested without network."""

from types import SimpleNamespace

import groq
import httpx

_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def rate_limited(retry_after: str | None = None) -> groq.RateLimitError:
    headers = {"retry-after": retry_after} if retry_after else {}
    return groq.RateLimitError("rate limited", response=httpx.Response(429, request=_REQUEST, headers=headers), body=None)


def auth_failed() -> groq.AuthenticationError:
    return groq.AuthenticationError("invalid key", response=httpx.Response(401, request=_REQUEST), body=None)


def server_error() -> groq.InternalServerError:
    return groq.InternalServerError("server error", response=httpx.Response(503, request=_REQUEST), body=None)


def bad_request() -> groq.BadRequestError:
    return groq.BadRequestError("bad request", response=httpx.Response(400, request=_REQUEST), body=None)


def timed_out() -> groq.APITimeoutError:
    return groq.APITimeoutError(request=_REQUEST)


class FakeGroq:
    """Each key has its own queue of outcomes: a string reply or an exception to raise.

    An exhausted queue raises, so a test fails loudly if the client makes an
    unexpected call.
    """

    def __init__(self, scripts: dict[str, list]):
        self.scripts = scripts
        self.calls: list[tuple[str, dict]] = []

    def factory(self, *, api_key, timeout, max_retries):
        fake = self

        async def create(**request):
            fake.calls.append((api_key, request))
            outcome = fake.scripts[api_key].pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            message = SimpleNamespace(content=outcome)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def keys_called(self) -> list[str]:
        return [key for key, _ in self.calls]


def scripted_llm(*outcomes, max_attempts: int | None = None):
    """An LLMClient whose single key returns the given outcomes in order. Returns (llm, fake)."""
    from src.llm_client import LLMClient

    async def no_sleep(_):
        return None

    fake = FakeGroq({"test-key": list(outcomes)})
    llm = LLMClient(["test-key"], client_factory=fake.factory, sleep=no_sleep,
                    max_attempts=max_attempts or max(len(outcomes), 1))
    return llm, fake


def checked(text: str, caller: str = "+919000000001", session_id: str = "s1"):
    """A real CheckedMessage, produced by running the guard against a scripted 'allow'."""
    import asyncio
    import json

    from src.guards.input_guard import check

    llm, _ = scripted_llm(json.dumps({"verdict": "allow", "category": "none", "reason": "ok"}))
    return asyncio.run(check(text, caller=caller, session_id=session_id, llm=llm))

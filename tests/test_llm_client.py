import asyncio
import logging

import pytest

from src.llm_client import LLMClient, LLMError
from tests.fakes import FakeGroq, auth_failed, bad_request, rate_limited, scripted_llm, server_error, timed_out

MSG = [{"role": "user", "content": "hi"}]
KEY_A = "test-key-aaaa"
KEY_B = "test-key-bbbb"


def make_client(scripts, **kwargs):
    fake = FakeGroq(scripts)
    sleeps: list[float] = []

    async def record_sleep(seconds):
        sleeps.append(seconds)

    client = LLMClient(list(scripts), client_factory=fake.factory, sleep=record_sleep, **kwargs)
    return client, fake, sleeps


def run(coro):
    return asyncio.run(coro)


def test_success_on_first_try():
    client, fake, sleeps = make_client({KEY_A: ["hello"], KEY_B: []})
    result = run(client.complete(MSG, model="m"))
    assert (result.text, result.key_index, result.attempts) == ("hello", 1, 1)
    assert sleeps == []


def test_rate_limit_rotates_to_next_key_without_sleeping():
    client, fake, sleeps = make_client({KEY_A: [rate_limited()], KEY_B: ["ok"]})
    result = run(client.complete(MSG, model="m"))
    assert fake.keys_called() == [KEY_A, KEY_B]
    assert result.key_index == 2
    assert sleeps == []


def test_rate_limit_on_every_key_backs_off_and_honours_retry_after():
    client, fake, sleeps = make_client({KEY_A: [rate_limited(), "ok"], KEY_B: [rate_limited("3")]})
    result = run(client.complete(MSG, model="m"))
    assert result.text == "ok" and result.attempts == 3
    assert sleeps == [3.0]  # slept once, after both keys were limited, for retry-after


def test_timeout_and_server_error_are_retried_with_backoff():
    client, fake, sleeps = make_client({KEY_A: [timed_out(), "ok"], KEY_B: [server_error()]})
    result = run(client.complete(MSG, model="m"))
    assert result.text == "ok" and result.attempts == 3
    assert sleeps == [0.5, 1.0]


def test_rejected_key_is_disabled_for_later_calls():
    client, fake, _ = make_client({KEY_A: [auth_failed()], KEY_B: ["one", "two"]})
    run(client.complete(MSG, model="m"))
    run(client.complete(MSG, model="m"))
    assert fake.keys_called() == [KEY_A, KEY_B, KEY_B]
    assert client.active_keys == 1


def test_all_keys_rejected_raises():
    client, _, _ = make_client({KEY_A: [auth_failed()], KEY_B: [auth_failed()]})
    with pytest.raises(LLMError, match="rejected"):
        run(client.complete(MSG, model="m"))


def test_bad_request_is_not_retried():
    client, fake, _ = make_client({KEY_A: [bad_request()], KEY_B: []})
    with pytest.raises(LLMError, match="400"):
        run(client.complete(MSG, model="m"))
    assert len(fake.calls) == 1


def test_gives_up_after_max_attempts():
    client, fake, _ = make_client({KEY_A: [timed_out()] * 2, KEY_B: [timed_out()] * 2}, max_attempts=4)
    with pytest.raises(LLMError, match="gave up after 4"):
        run(client.complete(MSG, model="m"))
    assert len(fake.calls) == 4


def test_json_mode_parses_object():
    client, fake, _ = make_client({KEY_A: ['{"intent": "order_status"}'], KEY_B: []})
    result = run(client.complete_json(MSG, model="m"))
    assert result.data == {"intent": "order_status"}
    assert fake.calls[0][1]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("reply", ["not json", "[1, 2]"])
def test_json_mode_rejects_non_objects(reply):
    client, _, _ = make_client({KEY_A: [reply], KEY_B: []})
    with pytest.raises(LLMError):
        run(client.complete_json(MSG, model="m"))


def test_per_call_timeout_is_passed_through():
    client, fake, _ = make_client({KEY_A: ["ok"], KEY_B: []}, timeout=8.0)
    run(client.complete(MSG, model="m", timeout=2.0))
    assert fake.calls[0][1]["timeout"] == 2.0


def test_reasoning_models_get_low_effort_and_a_completion_budget():
    client, fake, _ = make_client({KEY_A: ["ok", "ok"], KEY_B: []})
    run(client.complete(MSG, model="openai/gpt-oss-20b", max_tokens=300))
    run(client.complete(MSG, model="some-other-model"))
    reasoning_call, other_call = fake.calls[0][1], fake.calls[1][1]
    assert reasoning_call["reasoning_effort"] == "low"
    assert reasoning_call["max_completion_tokens"] == 300
    assert "reasoning_effort" not in other_call


def test_no_keys_is_a_config_error():
    with pytest.raises(ValueError):
        LLMClient([])


def test_keys_never_appear_in_repr_or_logs(caplog):
    caplog.set_level(logging.INFO, logger="dhun")
    client, _, _ = make_client({KEY_A: [auth_failed()], KEY_B: [rate_limited()]}, max_attempts=2)
    with pytest.raises(LLMError):
        run(client.complete(MSG, model="m"))
    text = repr(client) + caplog.text
    assert "llm_key_disabled" in caplog.text
    assert KEY_A not in text and KEY_B not in text


def test_schema_requests_strict_structured_output():
    client, fake, _ = make_client({KEY_A: ['{"a": 1}'], KEY_B: []})
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    result = run(client.complete_json(MSG, model="m", schema=schema, label="probe"))
    fmt = fake.calls[0][1]["response_format"]
    assert fmt == {"type": "json_schema", "json_schema": {"name": "probe", "strict": True, "schema": schema}}
    assert result.data == {"a": 1}


def test_token_usage_is_recorded_per_label():
    from types import SimpleNamespace

    def factory(*, api_key, timeout, max_retries):
        async def create(**request):
            usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=usage)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    llm = LLMClient(["k"], client_factory=factory)
    result = asyncio.run(llm.complete([{"role": "user", "content": "hi"}], model="m", label="router"))
    asyncio.run(llm.complete([{"role": "user", "content": "hi"}], model="m", label="router"))
    assert (result.prompt_tokens, result.completion_tokens) == (120, 30)
    assert llm.usage == {"router": {"calls": 2, "prompt_tokens": 240, "completion_tokens": 60}}


def test_missing_usage_is_none_not_an_error():
    llm, _ = scripted_llm("ok")
    result = asyncio.run(llm.complete([{"role": "user", "content": "hi"}], model="m", label="x"))
    assert result.prompt_tokens is None and llm.usage["x"]["calls"] == 1

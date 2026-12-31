"""Usage passthrough, finish_reason, caller-owned HTTP client and raised errors.

All requests go through ``httpx.MockTransport``; nothing touches the network.
"""

import json
import logging
import traceback
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import openai
import pytest

from arshai.core.interfaces.illm import ILLMInput
from arshai.llms.ai_gateway import AIGatewayConfig, AIGatewayLLM
from arshai.llms.base_llm_client import LLMRequestError

SECRET = "provider-body-marker"
PROMPT = "prompt-marker"
BASE_USAGE = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}


def _completion(usage=BASE_USAGE, finish_reason="stop", message=None):
    choice = {
        "index": 0,
        "message": message or {"role": "assistant", "content": "hi"},
    }
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return {
        "id": "resp-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [choice],
        "usage": usage,
    }


def _llm(*responses, **config):
    """Client whose transport replays ``responses`` (status, json) in order."""
    queue = list(responses) or [(200, _completion())]

    def handler(request):
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(body, str):
            headers = {"content-type": "text/event-stream"}
            return httpx.Response(status, text=body, headers=headers)
        return httpx.Response(status, json=body)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm = AIGatewayLLM(
        AIGatewayConfig(
            model="m",
            base_url="https://gw.example",
            gateway_token="t",
            max_retries=0,
            http_client=http_client,
            **config,
        )
    )
    return llm, http_client


def lookup(key: str) -> str:
    """Look up a key."""
    return "value"


def _input(tools=False):
    return ILLMInput(
        system_prompt="s",
        user_message=PROMPT,
        regular_functions={"lookup": lookup} if tools else {},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True])
async def test_extra_usage_fields_passed_through(tools):
    extra = {"cost": 0.0012, "prompt_tokens_details": {"cached_tokens": 4}}
    llm, _ = _llm((200, _completion(usage={**BASE_USAGE, **extra})))

    usage = (await llm.chat(_input(tools)))["usage"]

    assert usage["provider_usage"] == extra
    assert usage["input_tokens"] == 10
    assert usage["total_tokens"] == 30


@pytest.mark.asyncio
async def test_no_provider_usage_key_when_nothing_extra():
    llm, _ = _llm()

    assert "provider_usage" not in (await llm.chat(_input()))["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True])
async def test_finish_reason_in_result(tools):
    llm, _ = _llm((200, _completion(finish_reason="length")))

    assert (await llm.chat(_input(tools)))["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_finish_reason_absent_when_not_given():
    llm, _ = _llm((200, _completion(finish_reason=None)))

    assert (await llm.chat(_input())).get("finish_reason") is None


@pytest.mark.asyncio
async def test_caller_owned_http_client_is_used_and_left_open():
    llm, http_client = _llm()

    assert (await llm.chat(_input()))["llm_response"] == "hi"
    llm.close()
    await llm.aclose()

    assert not http_client.is_closed
    await http_client.aclose()


@pytest.mark.asyncio
async def test_config_timeout_applies_to_caller_owned_client():
    llm, _ = _llm(timeout=7.0)

    assert llm._client.timeout == 7.0


@pytest.mark.asyncio
async def test_errors_returned_as_dict_by_default():
    llm, _ = _llm((429, {"error": {"message": SECRET}}))

    result = await llm.chat(_input())

    assert result["llm_response"] is None
    assert SECRET in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True])
async def test_raise_errors_is_typed_and_content_free(tools, caplog):
    llm, _ = _llm((429, {"error": {"message": SECRET}}), raise_errors=True)

    with caplog.at_level(logging.DEBUG, logger="AIGatewayLLM"):
        caplog.set_level(logging.DEBUG, logger=llm.logger.name)
        with pytest.raises(LLMRequestError) as caught:
            await llm.chat(_input(tools))

    error = caught.value
    assert error.status_code == 429
    assert isinstance(error.__cause__, openai.RateLimitError)
    assert str(error) == "RateLimitError (status=429)"
    failures = [r for r in caplog.records if r.name == llm.logger.name]
    assert any("RateLimitError (status=429)" in r.getMessage() for r in failures)
    for record in failures:
        assert SECRET not in record.getMessage()
        assert PROMPT not in record.getMessage()


@pytest.mark.asyncio
async def test_raise_errors_without_status_code():
    llm, _ = _llm((200, {"choices": []}), raise_errors=True)

    with pytest.raises(LLMRequestError) as caught:
        await llm.chat(_input())

    assert caught.value.status_code is None
    assert str(caught.value) == "IndexError"


@pytest.mark.asyncio
async def test_raise_errors_on_max_turns():
    llm, _ = _llm(raise_errors=True)
    llm_input = _input(tools=True)
    llm_input.max_turns = 0

    with pytest.raises(LLMRequestError):
        await llm.chat(llm_input)


@pytest.mark.asyncio
async def test_raise_errors_keeps_provider_body_out_of_observability():
    llm, _ = _llm((500, {"error": {"message": SECRET}}), raise_errors=True)
    recorded = []

    class Recorder:
        config = SimpleNamespace(should_log_content=lambda _: False)

        def is_enabled(self):
            return True

        @asynccontextmanager
        async def observe_llm_call(self, **_):
            try:
                yield SimpleNamespace()
            except Exception as e:
                recorded.append("".join(traceback.format_exception(e)))
                raise

    llm.observability = Recorder()

    with pytest.raises(LLMRequestError) as caught:
        await llm.chat(_input())

    assert recorded and SECRET not in recorded[0]
    assert isinstance(caught.value.__cause__, openai.InternalServerError)


def _assert_content_free(caplog, llm, expected="RateLimitError (status=429)"):
    records = [r for r in caplog.records if r.name == llm.logger.name]
    errors = [r.getMessage() for r in records if r.levelno >= logging.ERROR]
    assert errors and all(expected in message for message in errors)
    for record in records:
        assert SECRET not in logging.Formatter().format(record)


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("method", ["chat", "stream"])
async def test_failure_log_is_content_free_by_default(method, tools, caplog):
    llm, _ = _llm((429, {"error": {"message": SECRET}}))

    with caplog.at_level(logging.DEBUG, logger=llm.logger.name):
        if method == "chat":
            result = await llm.chat(_input(tools))
        else:
            result = [chunk async for chunk in llm.stream(_input(tools))][-1]

    assert SECRET in result["error"]  # the returned value is unchanged
    _assert_content_free(caplog, llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("method", ["chat", "stream"])
async def test_outer_failure_log_is_content_free(method, observed, caplog):
    llm, _ = _llm()

    class Observed:
        config = SimpleNamespace(should_log_content=lambda _: False)

        def is_enabled(self):
            return True

        @asynccontextmanager
        async def observe_llm_call(self, **_):
            yield SimpleNamespace()

        observe_streaming_llm_call = observe_llm_call

    async def fail(_):
        raise ValueError(SECRET)

    async def fail_stream(_):
        raise ValueError(SECRET)
        yield

    llm._execute_chat, llm._execute_stream = fail, fail_stream
    if observed:
        llm.observability = Observed()

    with caplog.at_level(logging.DEBUG, logger=llm.logger.name):
        if method == "chat":
            result = await llm.chat(_input())
        else:
            result = [chunk async for chunk in llm.stream(_input())][-1]

    assert result["error"] == SECRET
    _assert_content_free(caplog, llm, "ValueError")


TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"key": "k"}'},
        }
    ],
}


def _turn(extra, message=None):
    return (200, _completion(usage={**BASE_USAGE, **extra}, message=message))


def _stream_turn(extra, delta):
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    events = [
        {**chunk, "choices": [{"index": 0, "delta": delta}]},
        {**chunk, "choices": [], "usage": {**BASE_USAGE, **extra}},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return (200, body)


async def _exchange(method, first, second):
    if method == "chat":
        llm, _ = _llm(_turn(first, TOOL_CALL), _turn(second))
        return (await llm.chat(_input(tools=True)))["usage"]
    call = {**TOOL_CALL["tool_calls"][0], "index": 0}
    llm, _ = _llm(
        _stream_turn(first, {"tool_calls": [call]}),
        _stream_turn(second, {"content": "hi"}),
    )
    return [chunk async for chunk in llm.stream(_input(tools=True))][-1]["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "stream"])
@pytest.mark.parametrize(
    "first, second", [({"cost": 1}, {"cost": 2}), ({"cost": 1}, {}), ({}, {"cost": 2})]
)
async def test_provider_usage_across_turns(method, first, second):
    usage = await _exchange(method, first, second)

    assert usage["provider_usage_turns"] == [first, second]
    assert usage.get("provider_usage") == (second or None)
    assert usage["total_tokens"] == 60


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "stream"])
async def test_no_provider_usage_keys_across_turns_when_nothing_extra(method):
    usage = await _exchange(method, {}, {})

    assert "provider_usage" not in usage
    assert "provider_usage_turns" not in usage


@pytest.mark.asyncio
async def test_single_turn_has_no_per_turn_list():
    llm, _ = _llm(_turn({"cost": 1}))

    usage = (await llm.chat(_input(tools=True)))["usage"]

    assert usage["provider_usage"] == {"cost": 1}
    assert "provider_usage_turns" not in usage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message, background",
    [
        ({"role": "assistant", "content": ""}, False),
        (TOOL_CALL, True),  # background calls only, no content
    ],
)
async def test_function_loop_stops_at_max_turns(message, background):
    llm, _ = _llm()
    calls = []

    async def create(**_):
        calls.append(1)
        if len(calls) > 3:  # guard: fail fast instead of looping forever
            raise RuntimeError("loop did not stop")
        return openai.types.chat.ChatCompletion.model_validate(
            _completion(finish_reason="length", message=message)
        )

    llm._client.chat.completions.create = create
    llm_input = ILLMInput(
        system_prompt="s",
        user_message=PROMPT,
        regular_functions={} if background else {"lookup": lookup},
        background_tasks={"lookup": lookup} if background else {},
        max_turns=3,
    )

    result = await llm.chat(llm_input)

    assert result["error"] == "Maximum function calling turns reached"
    assert len(calls) == 3

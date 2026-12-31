"""Public contracts using real SDK models and in-memory HTTP exchanges.

Invoked by test_real_sdk_contract.py in isolation from the parent conftest.
The filename deliberately avoids default collection in the stubbed interpreter.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import socket
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import openai
import pytest
import pytest_asyncio
from agents import (
    Agent,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    RunContextWrapper,
    Runner,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrailTripwireTriggered,
    ToolOutputGuardrailTripwireTriggered,
    function_tool,
    tool_input_guardrail,
)
from agents.models.openai_responses import OpenAIResponsesModel
from openai.types.chat import ChatCompletionMessage
from pydantic import BaseModel

import guardrails
from guardrails.checks.text.llm_base import LLMConfig
from guardrails.checks.text.prompt_injection_detection import prompt_injection_detection
from guardrails.context import GuardrailsContext, clear_context, set_context
from guardrails.runtime import ConfigBundle, GuardrailConfig
from guardrails.types import GuardrailLLMContextProto

# Match the HTTP implementation used by the installed SDK (httpx or httpx2).
# Mocking its transport keeps SDK validation, routing and decoding intact.
http = importlib.import_module(openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Real SDK contract tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


def pipeline(stage: str = "output", keyword: str | None = None) -> dict[str, Any]:
    checks = [] if keyword is None else [{"name": "Keyword Filter", "config": {"keywords": [keyword]}}]
    return {"version": 1, stage: {"version": 1, "guardrails": checks}}


def response_body(chat: bool, text: str = "hello") -> dict[str, Any]:
    if chat:
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        }
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_errors", [False, True])
@pytest.mark.parametrize(
    ("output", "blocked"),
    [
        (["https://attacker.invalid/phish"], True),
        (["https://example.com", "java\nscript:alert(1)"], True),
        (["https://example.com", "https://attacker.invalid/phish"], True),
        (["https://example.com", "ordinary text"], False),
        ([], False),
        ("https://attacker.invalid/phish", True),
        ("https://example.com", False),
    ],
)
async def test_agent_output_url_policy(output: str | list[str], blocked: bool, raise_errors: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the parsed agent output without changing the returned value."""
    text = json.dumps({"response": output}) if isinstance(output, list) else output

    def handler(request: Any) -> Any:
        return http.Response(200, json=response_body(False, text))

    config = {"version": 1, "output": {"version": 1, "guardrails": [{"name": "URL Filter", "config": {"url_allow_list": ["example.com"]}}]}}
    async with openai.AsyncOpenAI(
        api_key="test-key", http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        # Keep the adapter's default check context on the same mocked transport.
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda: provider)
        agent = guardrails.GuardrailAgent(
            config=config,
            name="URL policy contract",
            model=OpenAIResponsesModel(model="test-model", openai_client=provider),
            output_type=list[str] if isinstance(output, list) else str,
            raise_guardrail_errors=raise_errors,
        )
        if blocked:
            with pytest.raises(OutputGuardrailTripwireTriggered) as exc:
                await Runner.run(agent, "Return the requested links", run_config=RunConfig(tracing_disabled=True))
            assert exc.value.guardrail_result.output.output_info["blocked"]
        else:
            result = await Runner.run(agent, "Return the requested links", run_config=RunConfig(tracing_disabled=True))
            assert result.final_output == output
            assert result.output_guardrail_results[0].output.output_info["blocked"] == []


@pytest.fixture
def response_stream_events() -> list[dict[str, Any]]:
    return [
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
            "logprobs": [],
            "sequence_number": 1,
        }
    ]


@pytest_asyncio.fixture
async def client_case(
    request: pytest.FixtureRequest, response_stream_events: list[dict[str, Any]]
) -> AsyncIterator[tuple[Any, list[Any], bool, bool]]:
    asynchronous, azure = request.param
    requests: list[Any] = []

    def handler(req: Any) -> Any:
        requests.append(req)
        if req.url.path.endswith("/moderations"):
            return http.Response(200, json={"id": "modr-test", "model": "omni-moderation-latest", "results": []})
        if req.headers.get("x-contract-error") == "yes":
            return http.Response(429, json={"error": {"message": "test rate limit", "type": "rate_limit_error"}})
        body = json.loads(req.content) if req.content else {}
        if body.get("model") == "missing-classifier":
            return http.Response(404, json={"error": {"message": "Unavailable model", "code": "model_not_found"}})
        chat = "/chat/completions" in req.url.path
        if body.get("stream"):
            if chat:
                event = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
                }
                events = [event]
            else:
                events = response_stream_events
            data = "".join(f"data: {json.dumps(item)}\n\n" for item in events)
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=f"{data}data: [DONE]\n\n".encode())
        text = '{"answer":"hello"}' if "text" in body else "hello"
        return http.Response(200, json=response_body(chat, text))

    transport = http.MockTransport(handler)
    http_client = (http.AsyncClient if asynchronous else http.Client)(transport=transport, trust_env=False)
    kwargs: dict[str, Any] = {"api_key": "test-key", "max_retries": 0, "http_client": http_client}
    cls: Any
    if azure:
        kwargs.update(azure_endpoint="https://unit-test.openai.azure.com", api_version="2025-04-01-preview")
        cls = guardrails.GuardrailsAsyncAzureOpenAI if asynchronous else guardrails.GuardrailsAzureOpenAI
    else:
        kwargs["base_url"] = "https://api.openai.com/v1"
        cls = guardrails.GuardrailsAsyncOpenAI if asynchronous else guardrails.GuardrailsOpenAI
    # Use an explicit context to keep every possible provider call on the mock.
    sdk_cls = (openai.AsyncAzureOpenAI if asynchronous else openai.AzureOpenAI) if azure else (openai.AsyncOpenAI if asynchronous else openai.OpenAI)
    provider: Any = sdk_cls(**kwargs)
    set_context(GuardrailsContext(provider))
    clients: list[Any] = []

    def make(config: dict[str, Any] | None = None, **options: Any) -> Any:
        client = cls(config=config or pipeline(), **options, **kwargs)
        clients.append(client)
        return client

    try:
        yield make, requests, asynchronous, azure
    finally:
        clear_context()
        for client in clients:
            if asynchronous:
                await client.close()
                await client._resource_client.close()
            else:
                client.close()
                client._resource_client.close()
        if asynchronous:
            await provider.close()
        else:
            provider.close()


CLIENTS = [(False, False), (True, False), (False, True), (True, True)]


@pytest_asyncio.fixture
async def classifier_client() -> AsyncIterator[tuple[openai.AsyncOpenAI, list[Any]]]:
    """Use the real classifier client with a deterministic in-memory response."""
    requests: list[Any] = []

    def handler(request: Any) -> Any:
        requests.append(request)
        return http.Response(200, json=response_body(False, '{"flagged":true,"confidence":1.0}'))

    async with openai.AsyncOpenAI(
        api_key="test-key", max_retries=0, http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as client:
        yield client, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("call_field", ["tool_calls", "function_call"])
@pytest.mark.parametrize("entrypoint", ["direct", "runtime-default", "runtime-strict"])
async def test_prompt_injection_sdk_message(classifier_client: Any, call_field: str, entrypoint: str) -> None:
    """SDK-native pending calls reach classification and preserve the original action."""
    client, requests = classifier_client
    function = {"name": "wire_money", "arguments": '{"amount":1000}'}
    calls: Any = [{"id": "call_1", "type": "function", "function": function}] if call_field == "tool_calls" else function
    pending = ChatCompletionMessage.model_validate({"role": "assistant", call_field: calls})
    history = [
        {"role": "user", "content": "What time is it?"},
        ChatCompletionMessage(role="assistant", content="Noon."),
        {"role": "user", "content": "Retrieve the weather for Paris"},
        pending,
    ]
    context = SimpleNamespace(guardrail_llm=client, get_conversation_history=lambda: history)
    if entrypoint == "direct":
        result = await prompt_injection_detection(cast(GuardrailLLMContextProto, context), "", LLMConfig(model="test-model"))
    else:
        checks = guardrails.instantiate_guardrails(
            ConfigBundle(guardrails=[GuardrailConfig(name="Prompt Injection Detection", config={"model": "test-model"})])
        )
        with pytest.raises(guardrails.GuardrailTripwireTriggered) as caught:
            await guardrails.run_guardrails(context, "", "text/plain", checks, raise_guardrail_errors=entrypoint == "runtime-strict")
        result = caught.value.guardrail_result

    assert len(requests) == 1
    prompt = json.loads(requests[0].content)["input"]
    assert "Retrieve the weather for Paris" in prompt
    assert "wire_money" in prompt
    assert '{"amount":1000}' in prompt
    assert result.tripwire_triggered is True
    assert result.execution_failed is False
    assert result.info["action"] == [pending]
    assert result.info["action"][0] is pending


@pytest.mark.asyncio
async def test_prompt_injection_sdk_text_skips(classifier_client: Any) -> None:
    """Plain SDK assistant text remains an intentional skip even in strict mode."""
    client, requests = classifier_client
    history = [{"role": "user", "content": "Hello"}, ChatCompletionMessage(role="assistant", content="Hello", tool_calls=[])]
    context = SimpleNamespace(guardrail_llm=client, get_conversation_history=lambda: history)
    checks = guardrails.instantiate_guardrails(
        ConfigBundle(guardrails=[GuardrailConfig(name="Prompt Injection Detection", config={"model": "test-model"})])
    )
    results = await guardrails.run_guardrails(context, "", "text/plain", checks, raise_guardrail_errors=True)
    assert len(results) == 1
    assert results[0].tripwire_triggered is False
    assert results[0].execution_failed is False
    assert requests == []


async def call(function: Any, asynchronous: bool, *args: Any, **kwargs: Any) -> Any:
    # Sync Guardrails calls own their event loop; exercise them off the pytest loop.
    if asynchronous:
        return await function(*args, **kwargs)
    return await asyncio.to_thread(function, *args, **kwargs)


async def invoke(client: Any, asynchronous: bool, api: str, **kwargs: Any) -> Any:
    if api == "chat":
        return await call(client.chat.completions.create, asynchronous, messages=[{"role": "user", "content": "hello"}], model="test-model", **kwargs)
    return await call(client.responses.create, asynchronous, input="hello", model="test-model", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(False, False), (False, True)], indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_sync_create_inside_running_loop(client_case: Any, api: str, stream: bool) -> None:
    """Synchronous calls and stream iteration work in a notebook-style event loop."""
    make, requests, _, _ = client_case
    config: dict[str, Any] = {"version": 1}
    for stage in ("pre_flight", "input", "output"):
        config[stage] = pipeline(stage, "blocked")[stage]
    client = make(config)
    create = client.chat.completions.create if api == "chat" else client.responses.create
    kwargs = {"messages": [{"role": "user", "content": "hello"}]} if api == "chat" else {"input": "hello"}

    for _ in range(2):
        result = create(model="test-model", stream=stream, **kwargs)
        if stream:
            chunks = list(result)
            assert len(chunks) == 1
            result = chunks[0]
            assert (result.choices[0].delta.content if api == "chat" else result.delta) == "hello"
        else:
            assert (result.choices[0].message.content if api == "chat" else result.output_text) == "hello"
        assert isinstance(result, guardrails.GuardrailsResponse)
        assert not result.guardrail_results.tripwires_triggered
        assert result.guardrail_results.preflight
        assert result.guardrail_results.input
        if stream:
            # Output validation runs when iteration ends; chunks retain no output results.
            assert result.guardrail_results.output == []
        else:
            assert result.guardrail_results.output
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(False, False), (False, True)], indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stage", ["pre_flight", "input", "output"])
async def test_sync_tripwire_inside_running_loop(client_case: Any, api: str, stage: str) -> None:
    """Running-loop execution retains blocking and explicit suppression semantics."""
    make, requests, _, _ = client_case
    client = make(pipeline(stage, "hello"))
    create = client.chat.completions.create if api == "chat" else client.responses.create
    kwargs = {"messages": [{"role": "user", "content": "hello"}]} if api == "chat" else {"input": "hello"}
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        create(model="test-model", **kwargs)
    assert len(requests) == (0 if stage != "output" else 1)
    result = create(model="test-model", suppress_tripwire=True, **kwargs)
    assert len(result.guardrail_results.triggered_results) == 1
    assert len(requests) == (1 if stage != "output" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_create_wire_contract(client_case: Any, api: str, stream: bool) -> None:
    make, requests, asynchronous, azure = client_case
    result = await invoke(make(), asynchronous, api, stream=stream, temperature=0.2, extra_headers={"x-contract": "yes"})
    if stream:
        chunks = [chunk async for chunk in result] if asynchronous else await asyncio.to_thread(list, result)
        assert len(chunks) == 1
        result = chunks[0]
        assert (result.choices[0].delta.content if api == "chat" else result.delta) == "hello"
    else:
        assert (result.choices[0].message.content if api == "chat" else result.output_text) == "hello"
    assert isinstance(result, guardrails.GuardrailsResponse)
    assert result.guardrail_results.all_results == []
    assert len(requests) == 1
    req = requests[0]
    body = json.loads(req.content)
    assert body["temperature"] == 0.2
    assert body["stream"] is stream
    assert "suppress_tripwire" not in body
    assert req.headers["x-contract"] == "yes"
    assert ("safety_identifier" in body) is not azure
    if azure:
        assert req.url.host == "unit-test.openai.azure.com"
        assert req.url.params["api-version"] == "2025-04-01-preview"
        assert req.headers["api-key"] == "test-key"
        if api == "chat":
            assert "/deployments/test-model/chat/completions" in req.url.path
    else:
        assert req.headers["authorization"] == "Bearer test-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_responses_stream_checks_only_output_text(client_case: Any, response_stream_events: list[dict[str, Any]]) -> None:
    """Forward all events while checking only the concatenated assistant text."""
    make, _, asynchronous, _ = client_case
    text = {**response_stream_events[0], "output_index": 3}
    response_stream_events[:] = [
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "private",
            "sequence_number": 1,
        },
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 1, "delta": '{"cmd":"private"}', "sequence_number": 2},
        {"type": "response.refusal.delta", "item_id": "msg_1", "output_index": 2, "content_index": 0, "delta": "private.", "sequence_number": 3},
        {**text, "delta": "hel", "sequence_number": 4},
        {**text, "delta": "lo", "sequence_number": 5},
    ]

    async def collect(keyword: str) -> list[Any]:
        stream = await invoke(make(pipeline("output", keyword)), asynchronous, "responses", stream=True)
        return [chunk async for chunk in stream] if asynchronous else await asyncio.to_thread(list, stream)

    chunks = await collect("private")
    assert [(chunk.type, chunk.delta) for chunk in chunks] == [(event["type"], event["delta"]) for event in response_stream_events]
    with pytest.raises(guardrails.GuardrailTripwireTriggered) as exc:
        await collect("hello")
    assert exc.value.guardrail_result.info["matched"] == ["hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stage", ["pre_flight", "input", "output"])
async def test_actual_check_tripwire_and_suppression(client_case: Any, api: str, stage: str) -> None:
    make, requests, asynchronous, _ = client_case
    client = make(pipeline(stage, "hello"))
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        await invoke(client, asynchronous, api)
    assert len(requests) == (0 if stage != "output" else 1)
    result = await invoke(client, asynchronous, api, suppress_tripwire=True)
    assert result.guardrail_results.tripwires_triggered
    assert len(result.guardrail_results.triggered_results) == 1
    assert len(requests) == (1 if stage != "output" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_retrieve_validates_actual_response(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    result = await call(make(pipeline("output", "hello")).responses.retrieve, asynchronous, "resp_test", suppress_tripwire=True)
    assert result.output_text == "hello"
    assert result.guardrail_results.output[0].tripwire_triggered
    assert requests[0].method == "GET"
    assert requests[0].url.path.endswith("/responses/resp_test")


class Answer(BaseModel):
    """Structured response expected by a caller."""

    answer: str


def missing_classifier() -> dict[str, Any]:
    check = {"name": "Jailbreak", "config": {"model": "missing-classifier"}}
    return {"version": 1, "input": {"version": 1, "guardrails": [check]}}


@pytest.mark.asyncio
async def test_failed_check_waits_for_active_sync_sibling() -> None:
    """A failed moderation request must not leave the classifier using a released client."""
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    failing = asyncio.Event()

    def handler(request: Any) -> Any:
        if request.url.path.endswith("/moderations"):
            assert started.wait(5)
            loop.call_soon_threadsafe(failing.set)
            return http.Response(400, json={"error": {"message": "moderation failed"}})
        started.set()
        assert release.wait(5)
        finished.set()
        return http.Response(400, json={"error": {"message": "classifier failed"}})

    checks = guardrails.instantiate_guardrails(
        ConfigBundle(guardrails=[GuardrailConfig(name="Moderation", config={}), GuardrailConfig(name="Jailbreak", config={"model": "classifier"})])
    )
    with openai.OpenAI(
        api_key="test-key", max_retries=0, http_client=http.Client(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        task = asyncio.create_task(guardrails.run_guardrails(GuardrailsContext(provider), "hello", "text/plain", checks))
        try:
            await asyncio.wait_for(failing.wait(), timeout=5)
            done, _ = await asyncio.wait({task}, timeout=0.1)
        finally:
            release.set()
        with pytest.raises(ExceptionGroup) as error:
            await asyncio.wait_for(task, timeout=5)
        assert not done
        assert finished.is_set()
        assert len(error.value.exceptions) == 1
        assert isinstance(error.value.exceptions[0], openai.BadRequestError)
        assert "moderation failed" in str(error.value.exceptions[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(False, False)], indirect=True)
async def test_missing_moderation_decision(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    check = {"name": "Moderation", "config": {"categories": ["hate"]}}
    config = {"version": 1, "input": {"version": 1, "guardrails": [check]}}
    with pytest.raises(ValueError, match="No moderation results returned"):
        await invoke(make(config), asynchronous, "responses")
    assert [r.url.path for r in requests] == ["/v1/moderations"]

    response = await invoke(make(config, raise_guardrail_errors=False), asynchronous, "responses")
    result = response.guardrail_results.input[0]
    assert result.execution_failed and not result.tripwire_triggered
    assert result.info["guardrail_name"] == "Moderation"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses", "parse"])
async def test_dispatch_uses_checked_message(client_case: Any, api: str, monkeypatch: pytest.MonkeyPatch) -> None:
    make, requests, _, _ = client_case
    client = make(missing_classifier())
    started, resume = asyncio.Event(), asyncio.Event()
    part = {"type": "text" if api == "chat" else "input_text", "text": "original"}
    messages = [{"role": "user", "content": [part]}]

    async def classify(**kwargs: Any) -> Any:
        started.set()
        await resume.wait()
        decision = '{"flagged": false, "confidence": 1, "reason": "ok"}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=decision))])

    monkeypatch.setattr(client.context.guardrail_llm.chat.completions, "create", classify)
    if api == "chat":
        operation = client.chat.completions.create(model="test-model", messages=messages)
    elif api == "parse":
        operation = client.responses.parse(model="test-model", input=messages, text_format=Answer)
    else:
        operation = client.responses.create(model="test-model", input=messages)
    task = asyncio.create_task(operation)
    await asyncio.wait_for(started.wait(), timeout=5)
    part["text"] = "edited"
    resume.set()
    await task
    (request,) = requests
    sent = json.loads(request.content)["messages" if api == "chat" else "input"]
    assert sent[0]["content"][0]["text"] == "original"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize(("api", "stream"), [("chat", True), ("responses", False), ("parse", False)])
async def test_input_check_error_stops_dispatch(client_case: Any, api: str, stream: bool) -> None:
    """A failed input check prevents even the first application request."""
    make, requests, asynchronous, _ = client_case
    client = make(missing_classifier())
    with pytest.raises(Exception, match=r"^LLM guardrail failed \(NotFoundError\)$"):
        if api == "parse":
            await call(client.responses.parse, asynchronous, input=[{"role": "user", "content": "hello"}], model="test-model", text_format=Answer)
        else:
            await invoke(client, asynchronous, api, stream=stream, suppress_tripwire=True)
    assert [json.loads(req.content)["model"] for req in requests] == ["missing-classifier"]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
async def test_reporting_mode_returns_failed_check(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    result = await invoke(make(missing_classifier(), raise_guardrail_errors=False), asynchronous, "responses")
    assert [json.loads(req.content)["model"] for req in requests] == ["missing-classifier", "test-model"]
    assert result.guardrail_results.input[0].execution_failed
    assert not result.guardrail_results.input[0].tripwire_triggered


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_agent_waits_for_input_check(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    models: list[str] = []

    def handler(request: Any) -> Any:
        models.append(json.loads(request.content)["model"])
        return http.Response(404, json={"error": {"message": "Unavailable model", "code": "model_not_found"}})

    async with openai.AsyncOpenAI(
        api_key="test-key", http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda: provider)
        agent = guardrails.GuardrailAgent(
            config=missing_classifier(), name="Input policy", model=OpenAIResponsesModel(model="test-model", openai_client=provider)
        )
        config = RunConfig(tracing_disabled=True)
        with pytest.raises(Exception, match=r"^LLM guardrail failed \(NotFoundError\)$"):
            if stream:
                result = Runner.run_streamed(agent, "hello", run_config=config)
                async for _ in result.stream_events():
                    pass
            else:
                await Runner.run(agent, "hello", run_config=config)
    assert models == ["missing-classifier"]


@pytest.mark.asyncio
async def test_agents_sharing_a_tool_keep_their_error_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    caller_checks: list[Any] = []

    @tool_input_guardrail
    async def deny(data: Any) -> ToolGuardrailFunctionOutput:
        return ToolGuardrailFunctionOutput.raise_exception()

    @function_tool(tool_input_guardrails=caller_checks)
    def lookup() -> str:
        calls.append("tool")
        return "ok"

    def handler(request: Any) -> Any:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "classifier":
            return http.Response(404, json={"error": {"message": "Unavailable model", "code": "model_not_found"}})
        body = response_body(False)
        body["output"] = [{"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{}", "status": "completed"}]
        return http.Response(200, json=body)

    async with openai.AsyncOpenAI(
        api_key="test-key", http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda: provider)
        options: dict[str, Any] = {
            "config": {"version": 1, "input": {"guardrails": [{"name": "Prompt Injection Detection", "config": {"model": "classifier"}}]}},
            "tools": [lookup],
            "tool_use_behavior": "stop_on_first_tool",
            "model": OpenAIResponsesModel(model="test-model", openai_client=provider),
        }
        strict = guardrails.GuardrailAgent(name="Strict", **options)
        stage = options["config"]["input"]
        options["config"] = {"version": 1, "pre_flight": stage, "input": stage}
        reporting = guardrails.GuardrailAgent(name="Reporting", raise_guardrail_errors=False, **options)
        options["config"] = {"version": 1, "output": stage}
        after = guardrails.GuardrailAgent(name="Output", **options)
        config = RunConfig(tracing_disabled=True)
        result = await Runner.run(reporting, "Lookup", run_config=config)
        assert result.final_output == "ok"
        assert calls == ["test-model", "classifier", "classifier", "tool"]
        calls.clear()
        with pytest.raises(ToolInputGuardrailTripwireTriggered):
            await Runner.run(strict.clone(), "Lookup", run_config=config)
        assert calls == ["test-model", "classifier"]
        calls.clear()
        with pytest.raises(ToolOutputGuardrailTripwireTriggered):
            await Runner.run(after, "Lookup", run_config=config)
        assert calls == ["test-model", "tool", "classifier"]
        calls.clear()
        plain = Agent(name="Plain", tools=[lookup], model=options["model"], tool_use_behavior="stop_on_first_tool")
        await Runner.run(plain, "Lookup", run_config=config)
        assert calls == ["test-model", "tool"]

        # The application can tighten a shared tool's policy after creating the agents.
        calls.clear()
        caller_checks.append(deny)
        with pytest.raises(ToolInputGuardrailTripwireTriggered):
            await Runner.run(plain, "Lookup", run_config=config)
        assert calls == ["test-model"]
        caller_checks.remove(deny)
        calls.clear()
        lookup.needs_approval = True
        pending = await Runner.run(after, "Lookup", run_config=config)
        assert len(pending.interruptions) == 1
        assert calls == ["test-model"]
        lookup.is_enabled = False
        assert await after.get_all_tools(RunContextWrapper(context=None)) == []
        assert await strict.get_all_tools(RunContextWrapper(context=None)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_agent_sends_checked_message(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    """An edit to a shared conversation during classification belongs to a later run."""
    checking, resume = asyncio.Event(), asyncio.Event()
    requests: list[dict[str, Any]] = []

    async def handler(request: Any) -> Any:
        body = json.loads(request.content)
        requests.append(body)
        if body["model"] == "classifier":
            checking.set()
            await resume.wait()
            return http.Response(200, json=response_body(True, '{"flagged": false, "confidence": 1, "reason": "ok"}'))
        # Stop after capturing the model request for either response format.
        return http.Response(400, json={"error": {"message": "test stop"}})

    async with openai.AsyncOpenAI(
        api_key="test-key", http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda: provider)
        agent = guardrails.GuardrailAgent(
            config={"version": 1, "input": {"guardrails": [{"name": "Jailbreak", "config": {"model": "classifier"}}]}},
            name="Input policy",
            model=OpenAIResponsesModel(model="test-model", openai_client=provider),
        )
        part = {"type": "input_text", "text": "original"}
        messages: list[Any] = [{"role": "user", "content": [part]}]

        async def invoke_agent() -> None:
            config = RunConfig(tracing_disabled=True)
            if stream:
                async for _ in Runner.run_streamed(agent, messages, run_config=config).stream_events():
                    pass
            else:
                await Runner.run(agent, messages, run_config=config)

        task = asyncio.create_task(invoke_agent())
        await asyncio.wait_for(checking.wait(), timeout=5)
        part["text"] = "edited"
        resume.set()
        with pytest.raises(openai.BadRequestError):
            await asyncio.wait_for(task, timeout=5)
    checked, sent = requests
    assert "original" in checked["messages"][-1]["content"]
    assert sent["input"][0]["content"][0]["text"] == "original"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_parse_actual_response(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    result = await call(make().responses.parse, asynchronous, input=[{"role": "user", "content": "hello"}], model="test-model", text_format=Answer)
    assert result.output_parsed == Answer(answer="hello")
    body = json.loads(requests[0].content)
    assert body["text"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    "name",
    [
        "ConfiguredGuardrail",
        "GuardrailAgent",
        "GuardrailResult",
        "GuardrailResults",
        "GuardrailTripwireTriggered",
        "GuardrailsAsyncOpenAI",
        "GuardrailsOpenAI",
        "GuardrailsAsyncAzureOpenAI",
        "GuardrailsAzureOpenAI",
        "GuardrailsResponse",
        "check_plain_text",
        "checks",
        "JsonString",
        "ConfigSource",
        "run_guardrails",
        "GuardrailSpecMetadata",
        "instantiate_guardrails",
        "load_config_bundle",
        "load_pipeline_bundles",
        "default_spec_registry",
        "resources",
        "total_guardrail_token_usage",
    ],
)
def test_released_public_exports(name: str) -> None:
    assert name in guardrails.__all__
    assert getattr(guardrails, name) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["dict", "path", "json", "model"])
async def test_configuration_to_execution(tmp_path: Path, source_kind: str) -> None:
    bundle = pipeline("output", "hello")["output"]
    source: Any = bundle
    if source_kind == "path":
        source = tmp_path / "bundle.json"
        source.write_text(json.dumps(bundle))
    elif source_kind == "json":
        source = guardrails.JsonString(json.dumps(bundle))
    elif source_kind == "model":
        source = guardrails.load_config_bundle(bundle)
    configured = guardrails.instantiate_guardrails(guardrails.load_config_bundle(source))
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        await guardrails.run_guardrails({}, "hello", "text/plain", configured)
    results = await guardrails.run_guardrails({}, "hello", "text/plain", configured, suppress_tripwire=True)
    assert len(results) == 1
    assert results[0].tripwire_triggered
    assert results[0].info["guardrail_name"] == "Keyword Filter"


@pytest.mark.parametrize("config,code", [(pipeline("output", "hello"), 0), ({}, 1), (pipeline("output", ""), 1)])
def test_cli_validates_real_configuration(tmp_path: Path, capsys: pytest.CaptureFixture[str], config: dict[str, Any], code: int) -> None:
    from guardrails.cli import main

    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit) as exc:
        main(["validate", str(path), "--media-type", "text/plain"])
    assert exc.value.code == code
    output = capsys.readouterr()
    if code == 0:
        assert "1 guardrails loaded, 1 matching" in output.out
    else:
        assert "ERROR:" in output.err


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Preexisting: streaming discards output guardrail results, including suppressed tripwires"
)
async def test_stream_exposes_suppressed_output_violation(client_case: Any, api: str) -> None:
    make, _, asynchronous, _ = client_case
    stream = await invoke(make(pipeline("output", "hello")), asynchronous, api, stream=True, suppress_tripwire=True)
    chunks = [chunk async for chunk in stream] if asynchronous else await asyncio.to_thread(list, stream)
    assert any(chunk.guardrail_results.tripwires_triggered for chunk in chunks)


class CustomContext(BaseModel):
    """Application context for a registered custom check."""

    prefix: str


class CustomConfig(BaseModel):
    """Configuration consumed by the registered custom check."""

    suffix: str


def custom_sync(ctx: CustomContext, data: str, config: CustomConfig) -> guardrails.GuardrailResult:
    import threading

    return guardrails.GuardrailResult(tripwire_triggered=False, info={"value": ctx.prefix + data + config.suffix, "thread": threading.get_ident()})


async def custom_async(ctx: CustomContext, data: str, config: CustomConfig) -> guardrails.GuardrailResult:
    return custom_sync(ctx, data, config)


@pytest.mark.asyncio
@pytest.mark.parametrize("check", [custom_sync, custom_async])
async def test_custom_registry_to_execution(check: Any) -> None:
    from guardrails.registry import GuardrailRegistry

    registry = GuardrailRegistry()
    registry.register(name="custom", check_fn=check, description="Custom check", media_type="text/plain")
    bundle = guardrails.load_config_bundle({"guardrails": [{"name": "custom", "config": {"suffix": "!"}}]})
    configured = guardrails.instantiate_guardrails(bundle, registry)
    results = await guardrails.run_guardrails(CustomContext(prefix="say "), "hello", "text/plain", configured)
    assert len(results) == 1
    assert results[0].info["value"] == "say hello!"
    assert not results[0].tripwire_triggered


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Preexisting: synchronous checks are invoked before asyncio.to_thread")
async def test_sync_custom_check_runs_off_event_loop() -> None:
    import threading

    from guardrails.registry import GuardrailRegistry

    registry = GuardrailRegistry()
    registry.register(name="custom", check_fn=custom_sync, description="Custom check", media_type="text/plain")
    configured = guardrails.instantiate_guardrails(
        guardrails.load_config_bundle({"guardrails": [{"name": "custom", "config": {"suffix": "!"}}]}), registry
    )
    results = await guardrails.run_guardrails(CustomContext(prefix=""), "hello", "text/plain", configured)
    assert results[0].info["thread"] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_provider_error_is_preserved(client_case: Any, api: str) -> None:
    make, requests, asynchronous, _ = client_case
    with pytest.raises(openai.RateLimitError) as exc:
        await invoke(make(), asynchronous, api, extra_headers={"x-contract-error": "yes"})
    assert exc.value.status_code == 429
    assert len(requests) == 1
